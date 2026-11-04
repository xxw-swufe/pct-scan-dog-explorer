cmake_minimum_required(VERSION 3.8)
project(dog_mapping)

find_package(ament_cmake REQUIRED)

install(DIRECTORY config
  DESTINATION share/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(octomap_config test/test_octomap_config.py)
endif()

ament_package()
