cmake_minimum_required(VERSION 3.8)
project(dog_navigation)

find_package(ament_cmake REQUIRED)

install(DIRECTORY config launch
  DESTINATION share/${PROJECT_NAME}
)
install(PROGRAMS
  scripts/m2a_check.py
  scripts/m2b_check.py
  DESTINATION lib/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(planner_config test/test_planner_config.py)
  ament_add_pytest_test(navigation_config test/test_navigation_config.py)
endif()

ament_package()
