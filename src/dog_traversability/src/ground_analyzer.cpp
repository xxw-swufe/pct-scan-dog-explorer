#include "dog_traversability/ground_analyzer.hpp"

namespace dog_traversability
{
namespace
{

bool stepTooLarge(
  const ColumnReading & here, const ColumnReading * other, double max_step, double resolution,
  double max_slope_rad)
{
  if (other == nullptr || !here.ground_known || !other->ground_known) {
    return false;
  }
  const double dz = std::abs(here.ground_z - other->ground_z);
  if (dz > max_step) {
    return true;
  }
  if (resolution > 1e-6 && std::atan2(dz, resolution) > max_slope_rad && dz > resolution) {
    return true;
  }
  return false;
}

}  // namespace

ColumnClass classifyColumn(
  const ColumnReading & here,
  const ColumnReading * east,
  const ColumnReading * north,
  const AnalysisParams & params)
{
  if (here.body_occupied) {
    return ColumnClass::Occupied;
  }
  if (stepTooLarge(here, east, params.max_step, params.resolution, params.max_slope_rad) ||
    stepTooLarge(here, north, params.max_step, params.resolution, params.max_slope_rad))
  {
    return ColumnClass::GroundInvalid;
  }
  if (here.body_unknown || !here.ground_known) {
    return ColumnClass::Unknown;
  }
  return ColumnClass::Traversable;
}

std::vector<ColumnClass> analyzeGround(
  const std::vector<ColumnReading> & columns,
  const GridSpec & spec,
  const AnalysisParams & params)
{
  std::vector<ColumnClass> out(columns.size(), ColumnClass::Unknown);
  for (int y = 0; y < spec.height; ++y) {
    for (int x = 0; x < spec.width; ++x) {
      const int i = y * spec.width + x;
      const ColumnReading * east = (x + 1 < spec.width) ? &columns[i + 1] : nullptr;
      const ColumnReading * north = (y + 1 < spec.height) ? &columns[i + spec.width] : nullptr;
      out[i] = classifyColumn(columns[i], east, north, params);
    }
  }
  return out;
}

std::vector<ColumnClass> bridgeSensorGaps(
  const std::vector<ColumnClass> & columns,
  int width,
  int height,
  int max_gap_cells)
{
  std::vector<ColumnClass> out = columns;
  auto nearest = [&](int x, int y, int dx, int dy) {
    for (int step = 1; step <= max_gap_cells; ++step) {
      const int xx = x + dx * step;
      const int yy = y + dy * step;
      if (xx < 0 || yy < 0 || xx >= width || yy >= height) {
        return ColumnClass::Unknown;
      }
      const auto kind = columns[yy * width + xx];
      if (kind != ColumnClass::Unknown) {
        return kind;
      }
    }
    return ColumnClass::Unknown;
  };
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      if (columns[y * width + x] != ColumnClass::Unknown) {
        continue;
      }
      const bool across =
        nearest(x, y, -1, 0) == ColumnClass::Traversable &&
        nearest(x, y, 1, 0) == ColumnClass::Traversable;
      const bool along =
        nearest(x, y, 0, -1) == ColumnClass::Traversable &&
        nearest(x, y, 0, 1) == ColumnClass::Traversable;
      if (across || along) {
        out[y * width + x] = ColumnClass::Traversable;
      }
    }
  }
  return out;
}

}  // namespace dog_traversability
