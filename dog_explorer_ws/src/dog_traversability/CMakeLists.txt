cmake_minimum_required(VERSION 3.8)
project(dog_traversability)

find_package(ament_cmake REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(octomap REQUIRED)
find_package(octomap_msgs REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(tf2_ros REQUIRED)

add_library(${PROJECT_NAME}_core
  src/collision_checker.cpp
  src/grid_generator.cpp
  src/ground_analyzer.cpp
  src/octomap_processor.cpp
)
target_include_directories(${PROJECT_NAME}_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  ${OCTOMAP_INCLUDE_DIRS}
)
ament_target_dependencies(${PROJECT_NAME}_core
  geometry_msgs nav_msgs octomap_msgs rclcpp sensor_msgs tf2_ros
)
target_link_libraries(${PROJECT_NAME}_core ${OCTOMAP_LIBRARIES})

add_executable(traversability_node src/traversability_node.cpp)
target_include_directories(traversability_node PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  ${OCTOMAP_INCLUDE_DIRS}
)
ament_target_dependencies(traversability_node
  geometry_msgs nav_msgs octomap_msgs rclcpp sensor_msgs tf2_ros
)
target_link_libraries(traversability_node ${PROJECT_NAME}_core ${OCTOMAP_LIBRARIES})

install(TARGETS ${PROJECT_NAME}_core traversability_node
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION lib/${PROJECT_NAME}
)
install(DIRECTORY config launch rviz
  DESTINATION share/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_classifier test/test_classifier.cpp)
  target_include_directories(test_classifier PUBLIC include)
  target_link_libraries(test_classifier ${PROJECT_NAME}_core ${OCTOMAP_LIBRARIES})
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(geometry test/test_robot_geometry.py)
endif()

ament_package()
