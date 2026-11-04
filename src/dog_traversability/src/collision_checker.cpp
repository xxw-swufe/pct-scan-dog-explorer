#include "dog_traversability/collision_checker.hpp"

#include <algorithm>
#include <cmath>

namespace dog_traversability
{

std::vector<int8_t> configurationSpace(
  const std::vector<ColumnClass> & columns,
  const GridSpec & spec,
  double obstacle_radius,
  double unknown_radius)
{
  const int w = spec.width;
  const int h = spec.height;
  std::vector<int8_t> out(columns.size(), 0);
  const auto paint = [&](int x, int y, double radius, int8_t value) {
    const int rad_cells = std::max(0, static_cast<int>(std::ceil(radius / spec.resolution)));
    const double r2 = radius * radius;
    for (int dy = -rad_cells; dy <= rad_cells; ++dy) {
        const int yy = y + dy;
        if (yy < 0 || yy >= h) {
          continue;
        }
        for (int dx = -rad_cells; dx <= rad_cells; ++dx) {
          const int xx = x + dx;
          if (xx < 0 || xx >= w) {
            continue;
          }
          const double dist2 = (dx * spec.resolution) * (dx * spec.resolution) +
            (dy * spec.resolution) * (dy * spec.resolution);
          if (dist2 > r2) {
            continue;
          }
          int8_t & cell = out[yy * w + xx];
          if (value == 100 || cell != 100) {
            cell = value;
          }
        }
      }
  };
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      const auto kind = columns[y * w + x];
      if (kind == ColumnClass::Occupied || kind == ColumnClass::GroundInvalid) {
        paint(x, y, obstacle_radius, 100);
      } else if (kind == ColumnClass::Unknown) {
        paint(x, y, unknown_radius, -1);
      }
    }
  }
  return out;
}

bool sweptFootprintHits(
  const std::vector<int8_t> & grid,
  const GridSpec & spec,
  double x0, double y0, double x1, double y1,
  double radius)
{
  const double dx = x1 - x0;
  const double dy = y1 - y0;
  const double length = std::hypot(dx, dy);
  const int steps = std::max(1, static_cast<int>(std::ceil(length / (spec.resolution * 0.5))));
  const int rad_cells = std::max(0, static_cast<int>(std::ceil(radius / spec.resolution)));
  for (int s = 0; s <= steps; ++s) {
    const double t = static_cast<double>(s) / static_cast<double>(steps);
    const double x = x0 + t * dx;
    const double y = y0 + t * dy;
    const int cx = static_cast<int>(std::floor((x - spec.origin_x) / spec.resolution));
    const int cy = static_cast<int>(std::floor((y - spec.origin_y) / spec.resolution));
    for (int iy = cy - rad_cells; iy <= cy + rad_cells; ++iy) {
      for (int ix = cx - rad_cells; ix <= cx + rad_cells; ++ix) {
        if (ix < 0 || iy < 0 || ix >= spec.width || iy >= spec.height) {
          return true;
        }
        const double px = spec.origin_x + (ix + 0.5) * spec.resolution;
        const double py = spec.origin_y + (iy + 0.5) * spec.resolution;
        if (std::hypot(px - x, py - y) > radius) {
          continue;
        }
        if (grid[iy * spec.width + ix] != 0) {
          return true;
        }
      }
    }
  }
  return false;
}

}  // namespace dog_traversability
