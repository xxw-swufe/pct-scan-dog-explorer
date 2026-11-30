#include "dog_traversability/grid_generator.hpp"

#include <cstring>

#include "sensor_msgs/point_cloud2_iterator.hpp"

namespace dog_traversability
{

nav_msgs::msg::OccupancyGrid makeOccupancyGrid(
  const std::vector<int8_t> & cells,
  const GridSpec & spec,
  const std::string & frame_id)
{
  nav_msgs::msg::OccupancyGrid grid;
  grid.header.frame_id = frame_id;
  grid.info.resolution = static_cast<float>(spec.resolution);
  grid.info.width = static_cast<uint32_t>(spec.width);
  grid.info.height = static_cast<uint32_t>(spec.height);
  grid.info.origin.position.x = spec.origin_x;
  grid.info.origin.position.y = spec.origin_y;
  grid.info.origin.orientation.w = 1.0;
  grid.data.assign(cells.begin(), cells.end());
  return grid;
}

sensor_msgs::msg::PointCloud2 makeClassCloud(
  const std::vector<ColumnClass> & columns,
  const GridSpec & spec,
  const std::string & frame_id)
{
  sensor_msgs::msg::PointCloud2 cloud;
  cloud.header.frame_id = frame_id;
  sensor_msgs::PointCloud2Modifier modifier(cloud);
  modifier.setPointCloud2FieldsByString(2, "xyz", "rgb");
  modifier.resize(columns.size());
  sensor_msgs::PointCloud2Iterator<float> iter_x(cloud, "x");
  sensor_msgs::PointCloud2Iterator<float> iter_y(cloud, "y");
  sensor_msgs::PointCloud2Iterator<float> iter_z(cloud, "z");
  sensor_msgs::PointCloud2Iterator<float> iter_rgb(cloud, "rgb");
  for (int y = 0; y < spec.height; ++y) {
    for (int x = 0; x < spec.width; ++x) {
      const auto kind = columns[y * spec.width + x];
      *iter_x = static_cast<float>(spec.origin_x + (x + 0.5) * spec.resolution);
      *iter_y = static_cast<float>(spec.origin_y + (y + 0.5) * spec.resolution);
      uint8_t r = 80, g = 80, b = 80;
      float z = 0.05F;
      if (kind == ColumnClass::Occupied) {
        r = 220; g = 40; b = 40; z = 0.35F;
      } else if (kind == ColumnClass::GroundInvalid) {
        r = 230; g = 140; b = 20; z = 0.15F;
      } else if (kind == ColumnClass::Traversable) {
        r = 40; g = 180; b = 80; z = 0.02F;
      }
      *iter_z = z;
      const uint32_t packed = (static_cast<uint32_t>(r) << 16) |
        (static_cast<uint32_t>(g) << 8) | static_cast<uint32_t>(b);
      float rgb = 0.F;
      std::memcpy(&rgb, &packed, sizeof(float));
      *iter_rgb = rgb;
      ++iter_x; ++iter_y; ++iter_z; ++iter_rgb;
    }
  }
  return cloud;
}

}  // namespace dog_traversability
