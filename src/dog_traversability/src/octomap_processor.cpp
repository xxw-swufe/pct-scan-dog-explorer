#include "dog_traversability/octomap_processor.hpp"

#include <algorithm>
#include <cmath>

namespace dog_traversability
{

OctomapProcessor::OctomapProcessor(const RobotGeometry & robot, const AnalysisParams & params)
: robot_(robot), params_(params)
{
}

GridSpec OctomapProcessor::gridSpec(const octomap::OcTree & tree) const
{
  double min_x, min_y, min_z, max_x, max_y, max_z;
  tree.getMetricMin(min_x, min_y, min_z);
  tree.getMetricMax(max_x, max_y, max_z);
  const double res = params_.resolution > 0.0 ? params_.resolution : tree.getResolution();
  GridSpec spec;
  spec.resolution = res;
  spec.origin_x = std::floor(min_x / res) * res;
  spec.origin_y = std::floor(min_y / res) * res;
  spec.width = std::max(1, static_cast<int>(std::ceil((max_x - spec.origin_x) / res)));
  spec.height = std::max(1, static_cast<int>(std::ceil((max_y - spec.origin_y) / res)));
  return spec;
}

ColumnReading OctomapProcessor::sampleColumn(const octomap::OcTree & tree, double x, double y) const
{
  ColumnReading reading;
  const double res = params_.resolution;
  for (double z = 0.0; z <= params_.ground_max_z + 1e-6; z += res) {
    const octomap::OcTreeNode * node = tree.search(x, y, z);
    if (node != nullptr && tree.isNodeOccupied(node)) {
      reading.ground_z = z;
      reading.ground_known = true;
    }
  }
  if (!reading.ground_known) {
    const octomap::OcTreeNode * low = tree.search(x, y, params_.body_clearance);
    if (low != nullptr && !tree.isNodeOccupied(low)) {
      reading.ground_z = 0.0;
      reading.ground_known = true;
    }
  }

  const double z0 = reading.ground_z + params_.body_clearance;
  const double z1 = reading.ground_z + robot_.height;
  // A low free voxel means the body was actually swept. Rays over a short
  // obstacle do not clear the column. Missing voxels alone stay unknown.
  bool low_free = false;
  const double low_limit = reading.ground_z + std::min(0.40, robot_.height);
  for (double z = z0; z <= z1 + 1e-6; z += res) {
    const octomap::OcTreeNode * node = tree.search(x, y, z);
    if (node == nullptr) {
      continue;
    }
    if (tree.isNodeOccupied(node)) {
      reading.body_occupied = true;
    } else if (z <= low_limit) {
      low_free = true;
    }
  }
  reading.body_unknown = !reading.body_occupied && !low_free;
  return reading;
}

std::vector<ColumnReading> OctomapProcessor::sample(
  const octomap::OcTree & tree, const GridSpec & spec) const
{
  std::vector<ColumnReading> columns(static_cast<size_t>(spec.width * spec.height));
  for (auto & column : columns) {
    column.body_unknown = true;
  }
  const double res = spec.resolution;
  for (auto it = tree.begin_leafs(), end = tree.end_leafs(); it != end; ++it) {
    const double half = it.getSize() * 0.5;
    const double cx = it.getX();
    const double cy = it.getY();
    const double cz = it.getZ();
    const bool occupied = tree.isNodeOccupied(*it);
    const int x0 = std::max(0, static_cast<int>(std::floor((cx - half - spec.origin_x) / res)));
    const int x1 = std::min(spec.width - 1, static_cast<int>(std::floor((cx + half - spec.origin_x) / res)));
    const int y0 = std::max(0, static_cast<int>(std::floor((cy - half - spec.origin_y) / res)));
    const int y1 = std::min(spec.height - 1, static_cast<int>(std::floor((cy + half - spec.origin_y) / res)));
    for (int y = y0; y <= y1; ++y) {
      for (int x = x0; x <= x1; ++x) {
        ColumnReading & reading = columns[y * spec.width + x];
        if (occupied && cz <= params_.ground_max_z) {
          reading.ground_known = true;
          reading.ground_z = std::max(reading.ground_z, cz);
        }
        const double floor_z = reading.ground_known ? reading.ground_z : 0.0;
        const double low_limit = floor_z + std::min(0.40, robot_.height);
        const double body_top = floor_z + robot_.height;
        if (cz < floor_z + params_.body_clearance || cz > body_top) {
          continue;
        }
        if (occupied) {
          reading.body_occupied = true;
          reading.body_unknown = false;
        } else if (cz <= low_limit) {
          reading.body_unknown = false;
          if (!reading.ground_known) {
            reading.ground_known = true;
            reading.ground_z = 0.0;
          }
        }
      }
    }
  }
  return columns;
}

}  // namespace dog_traversability
