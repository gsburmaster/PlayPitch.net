import { useRef, useState, useEffect, useMemo } from "react";
import type { CardData } from "../../types";
import Card from "./Card";
import { FAN_STEP_DEG, phoneHandDimensions } from "./handLayout";

// The phone breakpoint in card.css.
const PHONE_QUERY = "(max-width: 767px)";

interface HandDisplayProps {
  cards: CardData[];
  faceUp: boolean;
  actionMask?: number[] | null;
  isMyTurn?: boolean;
  phase?: number;
  onPlayCard?: (index: number) => void;
}

// Red-black-red-black: Hearts, Clubs, Diamonds, Spades
const SUIT_ORDER: Record<number, number> = { 0: 0, 2: 1, 1: 2, 3: 3 };

function sortedHandIndices(cards: CardData[]): number[] {
  return cards
    .map((_, i) => i)
    .sort((a, b) => {
      const ca = cards[a];
      const cb = cards[b];
      // Jokers (suit === null) go last
      if (ca.suit === null && cb.suit !== null) return 1;
      if (ca.suit !== null && cb.suit === null) return -1;
      if (ca.suit === null && cb.suit === null) return 0;
      // Group by suit
      const suitDiff = SUIT_ORDER[ca.suit!] - SUIT_ORDER[cb.suit!];
      if (suitDiff !== 0) return suitDiff;
      // Within suit, rank ascending (low to high)
      return ca.rank - cb.rank;
    });
}

function useCardDimensions() {
  const [dims, setDims] = useState({ width: 80, overlap: 28, height: 112 });
  const [phoneWidth, setPhoneWidth] = useState<number | null>(null);
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const update = () => {
      const style = getComputedStyle(document.documentElement);
      const w = parseInt(style.getPropertyValue("--card-width")) || 80;
      const o = parseInt(style.getPropertyValue("--card-overlap")) || 28;
      const h = parseInt(style.getPropertyValue("--card-height")) || 112;
      setDims({ width: w, overlap: o, height: h });
      setPhoneWidth(window.matchMedia(PHONE_QUERY).matches ? document.documentElement.clientWidth : null);
    };
    update();
    window.addEventListener("resize", update);
    return () => window.removeEventListener("resize", update);
  }, []);

  return { ref, ...dims, phoneWidth };
}

export default function HandDisplay({ cards, faceUp, actionMask, isMyTurn, phase, onPlayCard }: HandDisplayProps) {
  const fixedDims = useCardDimensions();
  // Only once cards are being played: during bidding nothing is tapped, and on short
  // phones a taller nine-card hand covers the side players' bids.
  const { width: cardWidth, overlap, height: cardHeight } =
    fixedDims.phoneWidth !== null && phase === 2 ? phoneHandDimensions(fixedDims.phoneWidth, cards.length) : fixedDims;
  const displayOrder = useMemo(() => sortedHandIndices(cards), [cards]);

  if (!faceUp) {
    if (cards.length === 0) return null;
    return (
      <div className="hand-display face-down">
        <div className="d-flex align-items-center gap-1">
          <Card faceUp={false} />
          {cards.length > 1 && (
            <span className="badge bg-secondary">{cards.length}</span>
          )}
        </div>
      </div>
    );
  }

  const totalCards = cards.length;
  const totalWidth = totalCards > 0 ? cardWidth + (totalCards - 1) * overlap : 0;

  return (
    <div
      className="hand-display face-up"
      style={{
        width: totalWidth,
        height: cardHeight + 8,
        position: "relative",
        margin: "0 auto",
        // The cards size themselves from these.
        "--card-width": `${cardWidth}px`,
        "--card-height": `${cardHeight}px`,
      } as React.CSSProperties}
    >
      {displayOrder.map((origIdx, displayIdx) => {
        const card = cards[origIdx];
        const isPlayable = isMyTurn && phase === 2 && actionMask?.[origIdx] === 1;
        const isDimmed = isMyTurn && phase === 2 && actionMask?.[origIdx] === 0;

        const midpoint = (totalCards - 1) / 2;
        const rotation = (displayIdx - midpoint) * FAN_STEP_DEG;

        return (
          <Card
            key={`${card.suit}-${card.rank}-${origIdx}`}
            card={card}
            faceUp
            playable={isPlayable}
            dimmed={isDimmed}
            onClick={() => isPlayable && onPlayCard?.(origIdx)}
            style={{
              position: "absolute",
              left: displayIdx * overlap,
              transform: `rotate(${rotation}deg)`,
              transformOrigin: "bottom center",
              zIndex: displayIdx,
            }}
          />
        );
      })}
    </div>
  );
}
