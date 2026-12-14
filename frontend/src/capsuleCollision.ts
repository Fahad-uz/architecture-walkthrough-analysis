import { Box3, Line3, Vector3 } from "three";
import type { MeshBVH } from "three-mesh-bvh";
import { CAPSULE_RADIUS, EYE_HEIGHT } from "./navigation.ts";

/** Reuse per-player scratch space across manual and guided movement. */
export function createCapsuleResolver() {
  const box = new Box3();
  const segment = new Line3();
  const onTriangle = new Vector3();
  const onSegment = new Vector3();

  return function resolve(bvh: MeshBVH, previous: Vector3, position: Vector3) {
    segment.start.copy(position);
    segment.start.y = position.y - EYE_HEIGHT + CAPSULE_RADIUS + 0.05;
    segment.end.copy(position);
    // Resolving one jamb can push the capsule into the opposite jamb, even
    // outside the original query box. Only accept a step after a clear pass.
    for (let pass = 0; pass < 5; pass++) {
      box.makeEmpty().expandByPoint(segment.start).expandByPoint(segment.end).expandByScalar(CAPSULE_RADIUS);
      let blocked = false;
      bvh.shapecast({
        intersectsBounds: (bounds) => bounds.intersectsBox(box),
        intersectsTriangle: (triangle) => {
          const distance = triangle.closestPointToSegment(segment, onTriangle, onSegment);
          if (distance >= CAPSULE_RADIUS - 1e-5) return false;
          const direction = onSegment.sub(onTriangle);
          direction.y = 0;
          if (direction.lengthSq() < 1e-10) return false;
          blocked = true;
          direction.normalize();
          segment.start.addScaledVector(direction, CAPSULE_RADIUS - distance);
          segment.end.addScaledVector(direction, CAPSULE_RADIUS - distance);
          return false;
        },
      });
      if (!blocked) {
        position.copy(segment.end);
        return;
      }
    }
    // Opposing contacts did not converge. Prevent gradual motion through
    // undersized openings while allowing the next step to back away.
    position.copy(previous);
  };
}
