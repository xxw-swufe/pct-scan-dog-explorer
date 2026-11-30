cmake_minimum_required(VERSION 3.8)
project(dog_sim)

find_package(ament_cmake REQUIRED)

install(DIRECTORY config launch rviz urdf worlds
  DESTINATION share/${PROJECT_NAME}
)
install(PROGRAMS
  scripts/sim_adapters.py
  scripts/drive_pattern.py
  DESTINATION lib/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(extrinsic test/test_extrinsic.py)
endif()

ament_package()
