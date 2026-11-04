#include <memory>
#include <mutex>
#include <string>

#include "geometry_msgs/msg/point_stamped.hpp"
#include "nav_msgs/msg/occupancy_grid.hpp"
#include "octomap_msgs/conversions.h"
#include "octomap_msgs/msg/octomap.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/point_cloud2.hpp"
#include "sensor_msgs/point_cloud2_iterator.hpp"
#include "tf2_ros/buffer.h"
#include "tf2_ros/transform_listener.h"

#include "dog_traversability/collision_checker.hpp"
#include "dog_traversability/grid_generator.hpp"
#include "dog_traversability/ground_analyzer.hpp"
#include "dog_traversability/octomap_processor.hpp"

namespace dog_traversability
{
namespace
{

struct Xyz
{
  float x, y, z;
};

std::vector<Xyz> finitePoints(const sensor_msgs::msg::PointCloud2 & cloud)
{
  std::vector<Xyz> points;
  sensor_msgs::PointCloud2ConstIterator<float> ix(cloud, "x");
  sensor_msgs::PointCloud2ConstIterator<float> iy(cloud, "y");
  sensor_msgs::PointCloud2ConstIterator<float> iz(cloud, "z");
  for (; ix != ix.end(); ++ix, ++iy, ++iz) {
    if (std::isfinite(*ix) && std::isfinite(*iy) && std::isfinite(*iz)) {
      points.push_back({*ix, *iy, *iz});
    }
  }
  return points;
}

Xyz transformPoint(const Xyz & p, const geometry_msgs::msg::Transform & tf)
{
  const auto & q = tf.rotation;
  const double x = q.x, y = q.y, z = q.z, w = q.w;
  const double px = p.x, py = p.y, pz = p.z;
  Xyz out;
  out.x = static_cast<float>(
    (1 - 2 * (y * y + z * z)) * px + 2 * (x * y - z * w) * py + 2 * (x * z + y * w) * pz + tf.translation.x);
  out.y = static_cast<float>(
    2 * (x * y + z * w) * px + (1 - 2 * (x * x + z * z)) * py + 2 * (y * z - x * w) * pz + tf.translation.y);
  out.z = static_cast<float>(
    2 * (x * z - y * w) * px + 2 * (y * z + x * w) * py + (1 - 2 * (x * x + y * y)) * pz + tf.translation.z);
  return out;
}

}  // namespace

class TraversabilityNode : public rclcpp::Node
{
public:
  TraversabilityNode()
  : Node("traversability_node"),
    tf_buffer_(get_clock()),
    tf_listener_(tf_buffer_)
  {
    robot_ = loadRobot();
    params_ = loadParams();
    radius_ = declare_parameter<double>("circumscribed_radius", robot_.circumscribedRadius());
    processor_ = std::make_unique<OctomapProcessor>(robot_, params_);
    const auto latched = rclcpp::QoS(1).transient_local().reliable();
    grid_pub_ = create_publisher<nav_msgs::msg::OccupancyGrid>("traversability_map", latched);
    column_pub_ = create_publisher<nav_msgs::msg::OccupancyGrid>("traversability_columns", latched);
    local_pub_ = create_publisher<nav_msgs::msg::OccupancyGrid>("traversability_local", latched);
    cloud_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>("traversability_voxels", latched);
    octomap_sub_ = create_subscription<octomap_msgs::msg::Octomap>(
      declare_parameter<std::string>("octomap_topic", "/octomap_binary"), latched,
      std::bind(&TraversabilityNode::onOctomap, this, std::placeholders::_1));
    cloud_sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
      declare_parameter<std::string>("cloud_topic", "/lidar/points"),
      rclcpp::SensorDataQoS(),
      std::bind(&TraversabilityNode::onCloud, this, std::placeholders::_1));
  }

private:
  RobotGeometry loadRobot()
  {
    RobotGeometry robot;
    robot.length = declare_parameter<double>("robot_length", 0.60);
    robot.width = declare_parameter<double>("robot_width", 0.40);
    robot.height = declare_parameter<double>("robot_height", 0.60);
    robot.footprint_padding = declare_parameter<double>("footprint_padding", 0.02);
    return robot;
  }

  AnalysisParams loadParams()
  {
    AnalysisParams params;
    params.resolution = declare_parameter<double>("resolution", 0.05);
    params.body_clearance = declare_parameter<double>("body_clearance", 0.12);
    params.ground_max_z = declare_parameter<double>("ground_max_z", 0.25);
    params.max_step = declare_parameter<double>("max_step", 0.10);
    params.max_slope_rad = declare_parameter<double>("max_slope_deg", 15.0) * M_PI / 180.0;
    params.local_size = declare_parameter<double>("local_size", 8.0);
    map_frame_ = declare_parameter<std::string>("map_frame", "map");
    robot_frame_ = declare_parameter<std::string>("robot_frame", "base_link");
    return params;
  }

  void onCloud(const sensor_msgs::msg::PointCloud2::SharedPtr msg)
  {
    std::lock_guard<std::mutex> lock(mutex_);
    latest_cloud_ = msg;
  }

  void onOctomap(const octomap_msgs::msg::Octomap::SharedPtr msg)
  {
    const auto now = nowOr(msg->header.stamp);
    if ((now - last_compute_).seconds() < 1.0 && last_compute_.nanoseconds() != 0) {
      return;
    }
    std::unique_ptr<octomap::AbstractOcTree> abstract(octomap_msgs::msgToMap(*msg));
    auto * decoded = dynamic_cast<octomap::OcTree *>(abstract.get());
    if (decoded == nullptr) {
      RCLCPP_WARN(get_logger(), "OctoMap message is not an OcTree");
      return;
    }
    std::unique_ptr<octomap::OcTree> tree(dynamic_cast<octomap::OcTree *>(abstract.release()));

    const GridSpec spec = processor_->gridSpec(*tree);
    const auto readings = processor_->sample(*tree, spec);
    auto classes = analyzeGround(readings, spec, params_);
    classes = bridgeSensorGaps(classes, spec.width, spec.height, 3);
    std::vector<int8_t> column_values(classes.size(), -1);
    for (size_t i = 0; i < classes.size(); ++i) {
      if (classes[i] == ColumnClass::Traversable) {
        column_values[i] = 0;
      } else if (classes[i] == ColumnClass::Occupied || classes[i] == ColumnClass::GroundInvalid) {
        column_values[i] = 100;
      }
    }
    auto column_grid = makeOccupancyGrid(column_values, spec, map_frame_);
    column_grid.header.stamp = msg->header.stamp;
    column_pub_->publish(column_grid);
    auto cells = configurationSpace(classes, spec, radius_, 0.0);
    auto grid = makeOccupancyGrid(cells, spec, map_frame_);
    auto voxels = makeClassCloud(classes, spec, map_frame_);
    const auto stamp = msg->header.stamp;
    grid.header.stamp = stamp;
    voxels.header.stamp = stamp;
    grid_pub_->publish(grid);
    cloud_pub_->publish(voxels);
    publishLocal(spec, classes, stamp);
    last_compute_ = now;
    int n_occ = 0, n_free = 0, n_unk = 0, n_bad = 0;
    for (const auto kind : classes) {
      if (kind == ColumnClass::Occupied) {++n_occ;}
      else if (kind == ColumnClass::Traversable) {++n_free;}
      else if (kind == ColumnClass::GroundInvalid) {++n_bad;}
      else {++n_unk;}
    }
    RCLCPP_INFO_THROTTLE(
      get_logger(), *get_clock(), 5000,
      "columns occ %d free %d unk %d ground_bad %d", n_occ, n_free, n_unk, n_bad);
  }

  void publishLocal(
    const GridSpec & spec, const std::vector<ColumnClass> & classes, const builtin_interfaces::msg::Time & stamp)
  {
    geometry_msgs::msg::TransformStamped base;
    try {
      base = tf_buffer_.lookupTransform(map_frame_, robot_frame_, tf2::TimePointZero);
    } catch (const tf2::TransformException &) {
      return;
    }
    const double cx = base.transform.translation.x;
    const double cy = base.transform.translation.y;
    const double half = params_.local_size * 0.5;
    GridSpec local = spec;
    const int x0 = std::max(0, static_cast<int>(std::floor((cx - half - spec.origin_x) / spec.resolution)));
    const int y0 = std::max(0, static_cast<int>(std::floor((cy - half - spec.origin_y) / spec.resolution)));
    const int x1 = std::min(spec.width, static_cast<int>(std::ceil((cx + half - spec.origin_x) / spec.resolution)));
    const int y1 = std::min(spec.height, static_cast<int>(std::ceil((cy + half - spec.origin_y) / spec.resolution)));
    if (x1 <= x0 || y1 <= y0) {
      return;
    }
    local.origin_x = spec.origin_x + x0 * spec.resolution;
    local.origin_y = spec.origin_y + y0 * spec.resolution;
    local.width = x1 - x0;
    local.height = y1 - y0;
    std::vector<ColumnClass> cropped(static_cast<size_t>(local.width * local.height), ColumnClass::Unknown);
    for (int y = 0; y < local.height; ++y) {
      for (int x = 0; x < local.width; ++x) {
        cropped[y * local.width + x] = classes[(y0 + y) * spec.width + (x0 + x)];
      }
    }
    stampLiveHits(cropped, local);
    auto cells = configurationSpace(cropped, local, radius_, 0.0);
    auto grid = makeOccupancyGrid(cells, local, map_frame_);
    grid.header.stamp = stamp;
    local_pub_->publish(grid);
  }

  void stampLiveHits(std::vector<ColumnClass> & columns, const GridSpec & spec)
  {
    sensor_msgs::msg::PointCloud2::SharedPtr cloud;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      cloud = latest_cloud_;
    }
    if (!cloud) {
      return;
    }
    geometry_msgs::msg::TransformStamped tf;
    try {
      tf = tf_buffer_.lookupTransform(map_frame_, cloud->header.frame_id, tf2::TimePointZero);
    } catch (const tf2::TransformException &) {
      return;
    }
    for (const auto point : finitePoints(*cloud)) {
      const Xyz world = transformPoint(point, tf.transform);
      if (world.z < params_.body_clearance || world.z > robot_.height) {
        continue;
      }
      const int ix = static_cast<int>(std::floor((world.x - spec.origin_x) / spec.resolution));
      const int iy = static_cast<int>(std::floor((world.y - spec.origin_y) / spec.resolution));
      if (ix < 0 || iy < 0 || ix >= spec.width || iy >= spec.height) {
        continue;
      }
      columns[iy * spec.width + ix] = ColumnClass::Occupied;
    }
  }

  rclcpp::Time nowOr(const builtin_interfaces::msg::Time & stamp) const
  {
    if (stamp.sec == 0 && stamp.nanosec == 0) {
      return get_clock()->now();
    }
    return rclcpp::Time(stamp);
  }

  RobotGeometry robot_;
  AnalysisParams params_;
  std::unique_ptr<OctomapProcessor> processor_;
  double radius_{0.389};
  std::string map_frame_;
  std::string robot_frame_;
  tf2_ros::Buffer tf_buffer_;
  tf2_ros::TransformListener tf_listener_;
  rclcpp::Time last_compute_{0, 0, RCL_ROS_TIME};
  std::mutex mutex_;
  sensor_msgs::msg::PointCloud2::SharedPtr latest_cloud_;
  rclcpp::Publisher<nav_msgs::msg::OccupancyGrid>::SharedPtr grid_pub_;
  rclcpp::Publisher<nav_msgs::msg::OccupancyGrid>::SharedPtr column_pub_;
  rclcpp::Publisher<nav_msgs::msg::OccupancyGrid>::SharedPtr local_pub_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr cloud_pub_;
  rclcpp::Subscription<octomap_msgs::msg::Octomap>::SharedPtr octomap_sub_;
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr cloud_sub_;
};

}  // namespace dog_traversability

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<dog_traversability::TraversabilityNode>());
  rclcpp::shutdown();
  return 0;
}
