import type { CSSProperties } from "react";
import type { MisdealEntry } from "../../contexts/GameContext";
import Card from "./Card";

interface MisdealOverlayProps {
  misdeals: MisdealEntry[];
}

// Small cards so a full nine-card hand fits on a phone.
const smallCards = { "--card-width": "40px", "--card-height": "56px" } as CSSProperties;

export default function MisdealOverlay({ misdeals }: MisdealOverlayProps) {
  return (
    <div className="game-overlay overlay-anim">
      <div className="overlay-content overlay-content-anim text-center">
        <h3>Misdeal!</h3>
        <p>No pointers or face cards in the hand dealt to:</p>
        {misdeals.map((m) => (
          <div key={m.seatIndex} style={{ marginBottom: "1rem" }}>
            <p style={{ marginBottom: "0.5rem" }}>
              <strong>{m.displayName}</strong>
            </p>
            <div style={{ ...smallCards, display: "flex", flexWrap: "wrap", justifyContent: "center", gap: "4px" }}>
              {m.hand.map((card, i) => (
                <Card key={i} card={card} />
              ))}
            </div>
          </div>
        ))}
        <p style={{ color: "rgba(255,255,255,0.6)", marginBottom: 0 }}>Reshuffling and redealing...</p>
      </div>
    </div>
  );
}
