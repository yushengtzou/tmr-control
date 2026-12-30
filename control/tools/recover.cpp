#include <franka/robot.h>
#include <franka/exception.h>
#include <iostream>
#include <string>
// Usage: recover <ip> [--recover]   Prints mode + errors; with --recover also clears a reflex. Sends no motion.
int main(int argc, char** argv) {
  try {
    franka::Robot robot(argv[1]);
    auto s = robot.readOnce();
    std::cout << "mode=" << static_cast<int>(s.robot_mode) << " current_errors=" << std::string(s.current_errors)
              << " last_motion_errors=" << std::string(s.last_motion_errors) << " success_rate=" << s.control_command_success_rate << std::endl;
    if (argc > 2 && std::string(argv[2]) == "--recover") {
      robot.automaticErrorRecovery();
      s = robot.readOnce();
      std::cout << "after recovery: mode=" << static_cast<int>(s.robot_mode) << " current_errors=" << std::string(s.current_errors) << std::endl;
    }
  } catch (const franka::Exception& e) { std::cout << "EXCEPTION: " << e.what() << std::endl; return 1; }
  return 0;
}
