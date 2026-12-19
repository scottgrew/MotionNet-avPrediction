# MotionNet

Motion prediction for the Waymo Open Motion Dataset, in Python and PyTorch. From one second of
a road user's history, the traffic around it, the lane geometry and the traffic-light states,
it predicts six possible paths for the next eight seconds, each with a confidence. A car
approaching a junction may turn or continue straight, and a single prediction would average
the two.

![Predictions through a junction](docs/media/predictions.gif)

*Orange boxes are the road users being predicted, and the orange lines are their predicted
paths. The boxes then move as they actually did. The white box is the Waymo car.*

## Results

minADE is the mean distance, in metres, between the recorded path and the closest of the six
predictions. Lower is better.

| minADE (m)                | 3 s  | 5 s  | 8 s   |
|---------------------------|------|------|-------|
| cars, validation          | 0.34 | 0.73 | 1.43  |
| cars, test                | 0.34 | 0.73 | 1.42  |
| cars, control             | 2.33 | 5.47 | 10.98 |
| pedestrians, validation   | 0.19 | 0.37 | 0.64  |
| pedestrians, test         | 0.19 | 0.37 | 0.64  |
| pedestrians, control      | 0.47 | 0.89 | 1.55  |
| cyclists, validation      | 0.37 | 0.70 | 1.26  |
| cyclists, test            | 0.37 | 0.70 | 1.26  |
| cyclists, control         | 1.14 | 2.26 | 4.17  |

Soft mAP, the metric Waymo ranks this challenge by, averaged over every object type and
horizon: 0.366 on validation, 0.361 on test.

Validation (44,097 scenes) and test (44,920 scenes) were graded by Waymo's evaluation server.
The control assumes constant speed and heading, scored with Waymo's metric code on the
validation scenes. The model has 13M parameters and was trained for 17 epochs on 122,352
scenes, a quarter of the training split.

## Method

1. Before training, the endpoints of the training paths are clustered with k-means into 54
   typical destinations per object type: straight and far, gentle left, hard right. These are
   the anchors.
2. Each road user being predicted is seen in its own frame, with its history, up to 47 other
   agents, 256 map chunks of up to 20 m each, and the traffic-light states.
3. A 6-layer transformer encoder reads the scene. A 6-round transformer decoder starts one
   query from each anchor and adjusts that anchor's straight path, and a second head scores
   how likely each anchor is.
4. Training uses a Gaussian likelihood on one anchor's path plus cross-entropy on the
   confidences, at every decoder round. The anchor trained is the one whose constant-speed
   straight path lies closest to the recorded path.
5. At prediction time the 54 paths are cut to the six Waymo scores.

Three choices shape the model:

- **Map chunks along the path.** The agents and map chunks a road user sees are the ones
  nearest the straight path it would cover in 8 s at its current velocity, so a fast one sees
  far ahead and a slow one sees around itself.
- **An output layer per object type.** Cars, pedestrians and cyclists share the decoder and
  each have their own final layer, so cyclists, about 2% of the road users, reuse what the
  others train.
- **Endpoint suppression.** Going down the 54 paths by confidence, a path is kept only if it
  ends at least 2.5 m from every path already kept, so the six cover different outcomes. A
  dropped path's probability moves to the nearest kept one.

```mermaid
flowchart TB
    RAW[("Waymo<br/>scenes")] --> VIEW["Each road user's view,<br/>in its own frame"]
    RAW --> ANCHORS[("54 typical<br/>destinations")]
    subgraph MODEL["Transformer"]
        ENCODER["Encoder"] --> DECODER["Decoder"]
    end
    VIEW --> ENCODER
    ANCHORS --> DECODER
    DECODER --> OUT[/"Six ranked<br/>8-second paths"/]
```

## Build and run

Needs Python 3.12, uv, and Docker for scoring. The data is the Waymo Open Motion Dataset, which
needs a Waymo account. No trained model is included.

```
make setup
make stage      # one .npz per scene
make anchors    # fit the 54 anchors
make train
make predict    # the model's predictions for the staged scenes
make official   # Waymo's metrics, in Docker
```

`make official` builds Waymo's scorer from a checkout of `waymo-open-dataset` (`SDK=<path>`).
`make help` lists the rest, including a live view in Rerun.

## Known limitations

- One training run, so run-to-run spread hasn't been measured.
- A stop point exactly at the scene's origin (the self-driving car's position at the
  current step) is stored as zeros, which also mean "no stop point", so that one is dropped.
  Fixing it needs a presence flag in the staged files and a restage.
