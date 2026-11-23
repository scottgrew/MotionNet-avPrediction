// Waymo's motion metrics for a submission over TFRecord shards.

#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "waymo_open_dataset/metrics/motion_metrics.h"
#include "waymo_open_dataset/metrics/motion_metrics_utils.h"
#include "waymo_open_dataset/protos/motion_submission.pb.h"
#include "waymo_open_dataset/protos/scenario.pb.h"

namespace wod = waymo::open_dataset;

namespace {

constexpr size_t kMetricCount = 6;
constexpr uint64_t kLengthBytes = 8, kCrcBytes = 4;
// uint64 length, uint32 length CRC, payload, uint32 payload CRC.
constexpr uint64_t kRecordOverheadBytes = kLengthBytes + 2 * kCrcBytes;

using PredictionMap =
    absl::flat_hash_map<std::string, wod::ScenarioPredictions>;

struct Scoring {
  PredictionMap predictions;
  std::unordered_set<std::string> scored;
  wod::BucketedMetricsStats total;
  wod::MotionMetricsConfig config = wod::GetChallengeConfig();
};

struct Row {
  std::string name;
  wod::Track::ObjectType type = wod::Track::TYPE_UNSET;
  std::array<double, kMetricCount> values{};
};

bool LoadSubmission(const std::string& path, PredictionMap* predictions) {
  std::ifstream file(path, std::ios::binary);
  const std::string bytes((std::istreambuf_iterator<char>(file)),
                          std::istreambuf_iterator<char>());
  wod::MotionChallengeSubmission submission;
  if (!file || !submission.ParseFromString(bytes)) {
    std::cerr << "cannot read submission " << path << "\n";
    return false;
  }
  for (const wod::ChallengeScenarioPredictions& challenge :
       submission.scenario_predictions()) {
    const std::string& id = challenge.scenario_id();
    wod::ScenarioPredictions converted;
    const wod::Status status =
        wod::ConvertChallengePredictions(challenge, &converted);
    if (predictions->count(id) > 0 || !status.ok()) {
      std::cerr << "scenario " << id << ": "
                << (status.ok() ? "duplicate id" : status.message()) << "\n";
      return false;
    }
    (*predictions)[id] = std::move(converted);
  }
  return true;
}

bool ScoreRecord(const std::string& payload, const std::string& shard,
                 Scoring* scoring) {
  wod::Scenario scenario;
  if (!scenario.ParseFromString(payload)) {
    std::cerr << shard << ": cannot parse a scenario\n";
    return false;
  }
  const std::string& id = scenario.scenario_id();
  if (scoring->predictions.count(id) == 0) return true;
  if (!scoring->scored.insert(id).second) {
    std::cerr << "scenario " << id << " appears twice in the shards\n";
    return false;
  }
  wod::BucketedMetricsStats stats;
  const wod::Status status = wod::ComputeMetricsStats(
      scoring->config, scoring->predictions.at(id), scenario, &stats);
  if (!status.ok()) {
    std::cerr << "scenario " << id << ": " << status.message() << "\n";
    return false;
  }
  scoring->total.Accumulate(stats);
  return true;
}

bool ScoreShard(const std::string& shard, Scoring* scoring) {
  std::ifstream file(shard, std::ios::binary | std::ios::ate);
  if (!file) {
    std::cerr << "cannot open shard " << shard << "\n";
    return false;
  }
  const auto file_size = static_cast<uint64_t>(file.tellg());
  file.seekg(0);
  std::string payload;
  for (uint64_t offset = 0; offset < file_size;) {
    unsigned char header[kLengthBytes];
    file.read(reinterpret_cast<char*>(header), kLengthBytes);
    uint64_t length = 0;
    for (int i = kLengthBytes - 1; i >= 0; --i)
      length = (length << 8) | header[i];
    if (file_size - offset < kRecordOverheadBytes ||
        length > file_size - offset - kRecordOverheadBytes) {
      std::cerr << shard << " at offset " << offset
                << ": truncated or oversized record\n";
      return false;
    }
    file.seekg(kCrcBytes, std::ios::cur);
    payload.resize(length);
    file.read(payload.data(), static_cast<std::streamsize>(length));
    file.seekg(kCrcBytes, std::ios::cur);
    if (!ScoreRecord(payload, shard, scoring)) return false;
    offset += kRecordOverheadBytes + length;
  }
  return true;
}

// Mean of each column over the rows, from unrounded values.
Row MeanOf(const std::string& name, const std::vector<Row>& rows) {
  Row mean;
  mean.name = name;
  for (const Row& row : rows) {
    for (size_t i = 0; i < kMetricCount; ++i) mean.values[i] += row.values[i];
  }
  for (double& value : mean.values) {
    value /= static_cast<double>(std::max<size_t>(rows.size(), 1));
  }
  return mean;
}

void PrintRow(const Row& row) {
  std::cout << row.name;
  for (double value : row.values) std::cout << " " << value;
  std::cout << "\n";
}

void PrintTable(const wod::MotionMetrics& metrics) {
  std::vector<Row> rows;
  for (const wod::MotionMetricsBundle& bundle : metrics.metrics_bundles()) {
    Row row;
    row.type = bundle.object_filter();
    row.name = wod::Track::ObjectType_Name(row.type) + "_" +
               std::to_string(bundle.measurement_step());
    row.values = {bundle.min_ade(),
                  bundle.min_fde(),
                  bundle.miss_rate(),
                  bundle.overlap_rate(),
                  bundle.mean_average_precision(),
                  bundle.soft_mean_average_precision()};
    rows.push_back(row);
  }
  std::cout << std::fixed << std::setprecision(6);
  std::cout << "breakdown minADE minFDE missRate overlapRate mAP softmAP\n";
  for (const Row& row : rows) PrintRow(row);
  for (wod::Track::ObjectType type :
       {wod::Track::TYPE_VEHICLE, wod::Track::TYPE_PEDESTRIAN,
        wod::Track::TYPE_CYCLIST}) {
    std::vector<Row> of_type;
    for (const Row& row : rows) {
      if (row.type == type) of_type.push_back(row);
    }
    PrintRow(MeanOf(wod::Track::ObjectType_Name(type) + "_Avg", of_type));
  }
  PrintRow(MeanOf("ALL_avg", rows));
}

}  // namespace

int main(int argc, char** argv) {
  std::vector<std::string> args(argv + 1, argv + argc);
  const bool subset = !args.empty() && args[0] == "--subset";
  if (subset) args.erase(args.begin());
  if (args.size() < 2) {
    std::cerr
        << "usage: compute_motion_metrics_main [--subset] SUBMISSION SHARD\n";
    return 1;
  }
  Scoring scoring;
  if (!LoadSubmission(args[0], &scoring.predictions)) return 1;
  for (size_t i = 1; i < args.size(); ++i) {
    if (!ScoreShard(args[i], &scoring)) return 1;
    std::cerr << args[i] << " done, " << scoring.scored.size()
              << " scenarios scored\n";
  }
  std::cerr << "scored " << scoring.scored.size() << " of "
            << scoring.predictions.size() << " submission scenarios\n";
  if (!subset && scoring.scored.size() != scoring.predictions.size()) {
    std::cerr << scoring.predictions.size() - scoring.scored.size()
              << " submission scenarios missing from the shards\n";
    return 1;
  }
  PrintTable(wod::ComputeMotionMetrics(&scoring.total));
  return 0;
}
