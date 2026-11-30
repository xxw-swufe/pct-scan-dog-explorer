#pragma once

#include <string>
#include <vector>

#include "nav_msgs/msg/occupancy_grid.hpp"
#include "sensor_msgs/msg/point_cloud2.hpp"

#include "dog_traversability/types.hpp"

namespace dog_traversability
{

nav_msgs::msg::OccupancyGrid makeOccupancyGrid(
  const std::vector<int8_t> & cells,
  const GridSpec & spec,
  const std::string & frame_id);

sensor_msgs::msg::PointCloud2 makeClassCloud(
  const std::vector<ColumnClass> & columns,
  const GridSpec & spec,
  const std::string & frame_id);

}  // namespace dog_traversability
