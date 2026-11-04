#pragma once

#include <cmath>
#include <cstdint>
#include <vector>

namespace dog_traversability
{

struct RobotGeometry
{
  double length{0.60};
  double width{0.40};
  double height{0.60};
  double footprint_padding{0.02};

  double circumscribedRadius() const
  {
    const double half_l = 0.5 * length + footprint_padding;
    const double half_w = 0.5 * width + footprint_padding;
    return std::hypot(half_l, half_w);
  }
};

struct AnalysisParams
{
  double resolution{0.05};
  double body_clearance{0.12};
  double ground_max_z{0.25};
  double max_step{0.10};
  double max_slope_rad{15.0 * M_PI / 180.0};
  double local_size{8.0};
};

enum class ColumnClass : uint8_t
{
  Traversable = 0,
  Occupied = 1,
  Unknown = 2,
  GroundInvalid = 3,
};

struct ColumnReading
{
  bool body_occupied{false};
  bool body_unknown{false};
  bool ground_known{false};
  double ground_z{0.0};
};

struct GridSpec
{
  double origin_x{0.0};
  double origin_y{0.0};
  double resolution{0.05};
  int width{0};
  int height{0};
};

}  // namespace dog_traversability
