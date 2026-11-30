#pragma once

#include <octomap/octomap.h>

#include "dog_traversability/types.hpp"

namespace dog_traversability
{

class OctomapProcessor
{
public:
  OctomapProcessor(const RobotGeometry & robot, const AnalysisParams & params);

  GridSpec gridSpec(const octomap::OcTree & tree) const;
  std::vector<ColumnReading> sample(const octomap::OcTree & tree, const GridSpec & spec) const;

private:
  ColumnReading sampleColumn(const octomap::OcTree & tree, double x, double y) const;

  RobotGeometry robot_;
  AnalysisParams params_;
};

}  // namespace dog_traversability
