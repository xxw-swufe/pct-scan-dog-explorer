#pragma once

#include <cstdint>
#include <vector>

#include "dog_traversability/types.hpp"

namespace dog_traversability
{

// Conservative disk of the padded robot. Occupied wins over unknown.
std::vector<int8_t> configurationSpace(
  const std::vector<ColumnClass> & columns,
  const GridSpec & spec,
  double obstacle_radius,
  double unknown_radius);

bool sweptFootprintHits(
  const std::vector<int8_t> & grid,
  const GridSpec & spec,
  double x0, double y0, double x1, double y1,
  double radius);

}  // namespace dog_traversability
