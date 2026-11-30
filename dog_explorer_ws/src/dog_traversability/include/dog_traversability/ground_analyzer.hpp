#pragma once

#include <vector>

#include "dog_traversability/types.hpp"

namespace dog_traversability
{

ColumnClass classifyColumn(
  const ColumnReading & here,
  const ColumnReading * east,
  const ColumnReading * north,
  const AnalysisParams & params);

std::vector<ColumnClass> analyzeGround(
  const std::vector<ColumnReading> & columns,
  const GridSpec & spec,
  const AnalysisParams & params);

// Fill unknown cells that sit in a short gap between observed free cells.
// The far side of the explored region stays unknown.
std::vector<ColumnClass> bridgeSensorGaps(
  const std::vector<ColumnClass> & columns,
  int width,
  int height,
  int max_gap_cells);

}  // namespace dog_traversability
