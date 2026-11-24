SHELL := bash
PYTHON ?= python3
# The formatter and linter live in a tool venv, not the project's Python.
TOOLS ?= $(HOME)/venvs/tracker/bin
SOURCES := womd/*.py *.py container/*.py tests/*.py

SHARDS ?= data/validation_raw/validation.tfrecord-00000-of-00150
STAGED ?= data/staged
STAGED_TRAINING ?= data/staged_training
ANCHORS ?= data/training_anchors_54_8s.npz
PCA ?= data/training_pca_basis.npz
CHECKPOINT ?= data/run41_session2/checkpoint.pt
PREDICTIONS ?= data/predictions.npz
BASELINE_PREDICTIONS ?= data/constant_velocity_predictions.npz
# Every agent near the SDC, for the planner. 1 m past the planner's 60 m, so
# float32 scene-frame rounding cannot drop an agent the planner keeps; the
# planner selects its 60 m exactly from its own world-frame positions.
NEARBY_PREDICTIONS ?= data/predictions_nearby.npz
NEARBY_RADIUS_METRES ?= 61
SCORE_DIRECTORY ?= data/score
ONNX ?= data/model.onnx
SUBMISSION ?= data/run41_validation_submission/submission.binproto
SUBSET ?=

ROLLING_DIRECTORY ?= data/rolling
ROLLING_SCENES ?= $(wordlist 1, 3, $(sort $(wildcard $(STAGED)/*.npz)))

FIRST ?= data/wds_eval/run41_shard0_pred.npz
SECOND ?= data/wds_eval/v6_ema_pred.npz
COUNT ?= 3
CSV ?= data/wd_pick.csv
SCENES_IDS ?=
OUT ?= data/wd_view
WD_REGRESSION ?= data/run41_session2/checkpoint.pt
WD_DIFFUSION ?= data/diffusion_gpu2h_v6/checkpoint.pt
WD_PREDICTOR ?= data/run41_session2/checkpoint.pt
WD_BASIS ?= data/pca_basis_8s_k32.npz

EPOCHS ?= 16
DECAY_FROM_EPOCH ?= 11
BATCH_SIZE ?= 64
WORKERS ?= 4
PREFETCH ?= 4
LEARNING_RATE ?= 5e-4
WARMUP_STEPS ?= 1000
GRADIENT_CLIP_NORM ?= 250.0
CHECKPOINT_EVERY_SECONDS ?= 300
STOP_AFTER_SECONDS ?= 42000

PROTO_CHECK_SCENARIOS ?= 100

EXPORT_SCENARIOS ?= 287
EXPORT_THREADS ?= 4

.DEFAULT_GOAL := help
.PHONY: help install protos test check stage anchors fit-pca train predict \
	predict-nearby baseline score official check-protos export live rolling \
	wd-pick wd-view

help: ## list the targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | \
		awk -F ':.*## ' '{printf "  make %-14s %s\n", $$1, $$2}'
	@echo "  any path or number above can be set: make score STAGED=..."

install: ## install the pinned dependencies
	$(PYTHON) -m pip install -r requirements.txt

protos: ## generate womd_protos/ from proto/
	$(PYTHON) -m grpc_tools.protoc --proto_path=proto --python_out=. \
		proto/womd_protos/scenario.proto proto/womd_protos/map.proto \
		proto/womd_protos/motion_submission.proto
	touch womd_protos/__init__.py

test: export OMP_NUM_THREADS = 1
test: export MKL_NUM_THREADS = 1
test: export OPENBLAS_NUM_THREADS = 1
test: export VECLIB_MAXIMUM_THREADS = 1
test: export NUMEXPR_NUM_THREADS = 1
test: export MKL_THREADING_LAYER = SEQUENTIAL
test: export KMP_DUPLICATE_LIB_OK = TRUE
test: export KMP_INIT_AT_FORK = FALSE
test: womd_protos ## run the test suite, under 30 seconds
	$(PYTHON) -m pytest tests/ -q

womd_protos:
	$(MAKE) protos

check: ## black, ruff (settings in pyproject.toml), headers, 80 columns
	$(TOOLS)/black --check --quiet $(SOURCES)
	$(TOOLS)/ruff check $(SOURCES)
	$(PYTHON) check_headers.py $(SOURCES)
	@! awk 'length > 80 {print FILENAME": "FNR}' $(SOURCES) Makefile | \
		grep . || (echo "lines over 80 columns" && false)

stage: womd_protos ## turn raw WOMD shards into one .npz per scenario
	$(PYTHON) stage.py $(STAGED) $(SHARDS) --skip-existing

anchors: ## fit the 54 anchors per object type on the training set
	$(PYTHON) fit_anchors.py $(STAGED_TRAINING) $(ANCHORS)

fit-pca: ## fit the future PCA basis; held-out metrics on STAGED
	$(PYTHON) fit_pca.py $(STAGED_TRAINING) $(PCA) --held-out $(STAGED)

train: ## train, resuming from the checkpoint if one exists
	$(PYTHON) train.py $(STAGED_TRAINING) $(CHECKPOINT) \
		--anchors $(ANCHORS) \
		--epochs $(EPOCHS) --decay-from-epoch $(DECAY_FROM_EPOCH) \
		--batch-size $(BATCH_SIZE) --workers $(WORKERS) \
		--prefetch $(PREFETCH) \
		--learning-rate $(LEARNING_RATE) \
		--warmup-steps $(WARMUP_STEPS) \
		--gradient-clip-norm $(GRADIENT_CLIP_NORM) \
		--checkpoint-every-seconds $(CHECKPOINT_EVERY_SECONDS) \
		--stop-after-seconds $(STOP_AFTER_SECONDS) \
		--mixed-precision --resume

predict: ## write the model's predictions for the staged scenarios
	$(PYTHON) submit.py $(CHECKPOINT) $(STAGED) $(PREDICTIONS)

predict-nearby: ## predict every agent near the SDC, for the planner
	$(PYTHON) submit.py --within $(NEARBY_RADIUS_METRES) $(CHECKPOINT) \
		$(STAGED) $(NEARBY_PREDICTIONS)

baseline: ## write the constant-velocity predictions
	$(PYTHON) submit.py --constant-velocity $(STAGED) \
		$(BASELINE_PREDICTIONS)

score: ## score the checkpoint with Waymo's metrics, in Docker
	$(PYTHON) scorer.py score $(CHECKPOINT) $(STAGED) \
		$(SCORE_DIRECTORY)

official: SHARDS = $(HOME)/data/womd/validation.tfrecord-*-of-00150
official: ## Waymo's motion metrics on a submission, in Docker
	shards=($(SHARDS)); mapped=(); \
	for s in "$${shards[@]}"; do \
		mapped+=("/womd/$${s#$(HOME)/data/womd/}"); \
	done; \
	docker build --platform linux/amd64 \
		--build-context sdk=$(HOME)/waymo-data/waymo-open-dataset \
		-f container/Dockerfile.official -t waymo-motion-eval container \
	&& docker run --rm --platform linux/amd64 \
		-v "$(CURDIR):/mnt:ro" -v "$(HOME)/data/womd:/womd:ro" \
		waymo-motion-eval $(SUBSET) /mnt/$(SUBMISSION) "$${mapped[@]}" \
		> $(dir $(SUBMISSION))official_metrics.txt \
	&& cat $(dir $(SUBMISSION))official_metrics.txt

check-protos: ## compare our protos with Waymo's, in Docker
	$(PYTHON) scorer.py check-reader $(firstword $(SHARDS)) \
		$(PROTO_CHECK_SCENARIOS)

export: ## export to ONNX, check it against torch, time both
	$(PYTHON) export_onnx.py $(STAGED) $(ONNX) \
		--checkpoint $(CHECKPOINT) --scenarios $(EXPORT_SCENARIOS) \
		--threads $(EXPORT_THREADS)

live: ## play staged scenes with live predictions on ws://127.0.0.1:8765
	$(PYTHON) live.py $(CHECKPOINT) $(STAGED)

rolling: ## record every-step predictions as .mcap for Lichtblick
	$(PYTHON) rolling.py $(CHECKPOINT) $(ROLLING_DIRECTORY) \
		$(ROLLING_SCENES)

wd-pick: ## scenes where two submissions' 8 s errors differ most
	$(PYTHON) wd_pick.py $(FIRST) $(SECOND) $(STAGED) \
		--count $(COUNT) --out $(CSV)

wd-view: ## record scenes at step 10 for Lichtblick: SCENES_IDS=...
	$(PYTHON) wd_view.py --regression $(WD_REGRESSION) \
		--diffusion $(WD_DIFFUSION) --predictor $(WD_PREDICTOR) \
		--basis $(WD_BASIS) --staged $(STAGED) $(OUT) $(SCENES_IDS)
