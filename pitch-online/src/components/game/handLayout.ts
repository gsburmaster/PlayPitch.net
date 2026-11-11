// On a phone, while cards are being played, the local hand is sized to fill the
// screen's width rather than using the fixed card sizes in card.css, so each
// card is easier to tap.

// Degrees each card in the fan turns from its neighbour.
export const FAN_STEP_DEG = 3;

// .game-table's side padding on phones.
const SIDE_PADDING = 8;

export interface HandDimensions {
  width: number;
  height: number;
  overlap: number; // how far each card sits to the right of the one before it
}

export function phoneHandDimensions(viewportWidth: number, cardCount: number): HandDimensions {
  const width = Math.min(110, Math.round(viewportWidth * 0.26));
  const height = Math.round(width * 1.4);
  if (cardCount < 2) return { width, height, overlap: 0 };

  // The outermost cards turn the most, so their top corners swing out past the hand's edges.
  const turn = ((FAN_STEP_DEG * (cardCount - 1)) / 2) * (Math.PI / 180);
  const swing = height * Math.sin(turn) - (width / 2) * (1 - Math.cos(turn));
  const room = viewportWidth - 2 * SIDE_PADDING - 2 * swing - width;
  const overlap = Math.min(Math.round(width * 0.6), Math.floor(room / (cardCount - 1)));
  return { width, height, overlap };
}
