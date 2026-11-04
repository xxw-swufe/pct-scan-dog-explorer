#include <cmath>

#include "gtest/gtest.h"

#include "dog_traversability/collision_checker.hpp"
#include "dog_traversability/ground_analyzer.hpp"

using dog_traversability::bridgeSensorGaps;

using dog_traversability::AnalysisParams;
using dog_traversability::ColumnClass;
using dog_traversability::ColumnReading;
using dog_traversability::GridSpec;
using dog_traversability::classifyColumn;
using dog_traversability::configurationSpace;

TEST(Classifier, BodyHitBeatsFreeSpaceAbove)
{
  AnalysisParams params;
  ColumnReading reading;
  reading.body_occupied = true;
  reading.ground_known = true;
  EXPECT_EQ(classifyColumn(reading, nullptr, nullptr, params), ColumnClass::Occupied);
}

TEST(Classifier, UnknownIsNotFree)
{
  AnalysisParams params;
  ColumnReading reading;
  reading.body_unknown = true;
  reading.ground_known = false;
  EXPECT_EQ(classifyColumn(reading, nullptr, nullptr, params), ColumnClass::Unknown);
}

TEST(Classifier, StepIsGroundInvalid)
{
  AnalysisParams params;
  params.max_step = 0.10;
  ColumnReading here;
  here.ground_known = true;
  here.ground_z = 0.0;
  ColumnReading other = here;
  other.ground_z = 0.25;
  EXPECT_EQ(classifyColumn(here, &other, nullptr, params), ColumnClass::GroundInvalid);
}

TEST(Bridge, FillsGapBetweenFreeCellsOnly)
{
  std::vector<ColumnClass> columns(5, ColumnClass::Unknown);
  columns[0] = ColumnClass::Traversable;
  columns[4] = ColumnClass::Traversable;
  const auto filled = bridgeSensorGaps(columns, 5, 1, 3);
  EXPECT_EQ(filled[2], ColumnClass::Traversable);
  columns[4] = ColumnClass::Occupied;
  const auto blocked = bridgeSensorGaps(columns, 5, 1, 3);
  EXPECT_EQ(blocked[2], ColumnClass::Unknown);
}

TEST(Collision, DiskCoversCircumscribedRadius)
{
  GridSpec spec;
  spec.origin_x = 0.0;
  spec.origin_y = 0.0;
  spec.resolution = 0.05;
  spec.width = 40;
  spec.height = 40;
  std::vector<ColumnClass> columns(40 * 40, ColumnClass::Traversable);
  columns[20 * 40 + 20] = ColumnClass::Occupied;
  const auto grid = configurationSpace(columns, spec, 0.389, 0.0);
  const int reach = static_cast<int>(std::floor(0.389 / 0.05));
  EXPECT_EQ(grid[20 * 40 + 20 + reach], 100);
  EXPECT_EQ(grid[20 * 40 + 20 + reach + 2], 0);
}
