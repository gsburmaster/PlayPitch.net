import { describe, it, expect } from "vitest";
import { FAN_STEP_DEG, phoneHandDimensions } from "../handLayout";

// Where the fanned hand's leftmost and rightmost pixels land on a centred screen.
function fanExtent(viewportWidth: number, cardCount: number) {
  const { width, height, overlap } = phoneHandDimensions(viewportWidth, cardCount);
  const handLeft = (viewportWidth - (width + (cardCount - 1) * overlap)) / 2;
  let left = Infinity;
  let right = -Infinity;
  for (let i = 0; i < cardCount; i++) {
    const turn = (i - (cardCount - 1) / 2) * FAN_STEP_DEG * (Math.PI / 180);
    const pivotX = handLeft + i * overlap + width / 2; // the card turns about its bottom centre
    for (const [x, y] of [[-width / 2, 0], [width / 2, 0], [-width / 2, -height], [width / 2, -height]]) {
      const turnedX = pivotX + x * Math.cos(turn) - y * Math.sin(turn);
      left = Math.min(left, turnedX);
      right = Math.max(right, turnedX);
    }
  }
  return { left, right };
}

describe("phoneHandDimensions", () => {
  it("keeps every hand on screen, inside the table's padding", () => {
    for (const viewportWidth of [320, 360, 375, 390, 402, 430, 440, 767]) {
      for (let cardCount = 1; cardCount <= 10; cardCount++) {
        const { left, right } = fanExtent(viewportWidth, cardCount);
        expect(left, `${cardCount} cards at ${viewportWidth}px`).toBeGreaterThanOrEqual(8);
        expect(right, `${cardCount} cards at ${viewportWidth}px`).toBeLessThanOrEqual(viewportWidth - 8);
      }
    }
  });

  it("makes cards bigger than the old fixed 68px phone size", () => {
    expect(phoneHandDimensions(320, 6).width).toBeGreaterThan(68);
    expect(phoneHandDimensions(390, 6)).toMatchObject({ width: 101, height: 141 });
    expect(phoneHandDimensions(767, 6).width).toBe(110);
  });

  it("gives each card of a six-card hand at least a 44px strip to tap from 375px up", () => {
    // The old layout gave every card except the last a 24px strip.
    for (const viewportWidth of [375, 390, 430]) {
      expect(phoneHandDimensions(viewportWidth, 6).overlap).toBeGreaterThanOrEqual(44);
    }
  });

  it("stops spreading a short hand apart once each card shows 60% of itself", () => {
    expect(phoneHandDimensions(390, 2).overlap).toBe(61);
    expect(phoneHandDimensions(390, 1).overlap).toBe(0);
  });
});
