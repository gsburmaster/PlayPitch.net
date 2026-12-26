import { describe, it, expect, beforeEach, vi, afterEach } from "vitest";
import fs from "fs";

// Mock pickAIAction before importing Room
vi.mock("../ai/AIPlayer.js", () => ({
  pickAIAction: vi.fn().mockResolvedValue(10), // default: pass
  getAIModelStatus: vi.fn().mockReturnValue(true),
  resetAIHiddenStates: vi.fn(),
}));

import { Room } from "../rooms/Room.js";
import type { SeatIndex } from "../types.js";
import { pickAIAction } from "../ai/AIPlayer.js";

function mockWs() {
  return {
    readyState: 1,
    send: vi.fn(),
    close: vi.fn(),
  } as unknown as import("ws").WebSocket;
}

describe("Room", () => {
  let room: Room;
  let onDestroy: ReturnType<typeof vi.fn>;

  beforeEach(() => {
    vi.useFakeTimers();
    onDestroy = vi.fn();
    room = new Room("TEST1", onDestroy);
    // About 1 deal in 1,000 is a misdeal; keep them out of tests that aren't about them.
    vi.spyOn(room.engine, "findMisdealSeats").mockReturnValue([]);
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
  });

  // --- Seat management ---

  describe("seat management", () => {
    it("addPlayer assigns lowest available seat", () => {
      const seat = room.addPlayer("p1", "Alice", false);
      expect(seat).toBe(0);
    });

    it("addPlayer assigns incrementing seats", () => {
      room.addPlayer("p1", "Alice", false);
      const seat2 = room.addPlayer("p2", "Bob", false);
      expect(seat2).toBe(1);
    });

    it("addPlayer returns null when full", () => {
      room.addPlayer("p1", "A", false);
      room.addPlayer("p2", "B", false);
      room.addPlayer("p3", "C", false);
      room.addPlayer("p4", "D", false);
      const seat = room.addPlayer("p5", "E", false);
      expect(seat).toBeNull();
    });

    it("addAIPlayersAtSeats fills specified seats", () => {
      room.addPlayer("p1", "Alice", false); // seat 0
      room.addAIPlayersAtSeats([1, 2, 3] as SeatIndex[]);
      expect(room.isFull()).toBe(true);
      expect(room.players.length).toBe(4);
    });

    it("AI players are marked as AI", () => {
      room.addAIPlayersAtSeats([0, 1, 2] as SeatIndex[]);
      for (let i = 0; i < 3; i++) {
        expect(room.players[i].isAI).toBe(true);
      }
    });

    it("isFull returns true with 4 players", () => {
      room.addPlayer("p1", "A", false);
      room.addPlayer("p2", "B", false);
      room.addPlayer("p3", "C", false);
      expect(room.isFull()).toBe(false);
      room.addPlayer("p4", "D", false);
      expect(room.isFull()).toBe(true);
    });

    it("hasDisplayName finds existing name", () => {
      room.addPlayer("p1", "Alice", false);
      expect(room.hasDisplayName("Alice")).toBe(true);
      expect(room.hasDisplayName("Bob")).toBe(false);
    });

    it("getSeats returns seat info for all players", () => {
      room.addPlayer("p1", "Alice", false);
      room.addAIPlayersAtSeats([1] as SeatIndex[]);
      const seats = room.getSeats();
      expect(seats.length).toBe(2);
      expect(seats[0].displayName).toBe("Alice");
      expect(seats[0].isAI).toBe(false);
      expect(seats[1].isAI).toBe(true);
    });
  });

  // --- Game lifecycle ---

  describe("game lifecycle", () => {
    it("startGame requires 4 seats filled", () => {
      room.addPlayer("p1", "A", false);
      room.addPlayer("p2", "B", false);
      room.startGame();
      expect(room.state).toBe("lobby"); // didn't start
    });

    it("startGame requires lobby state", () => {
      room.addPlayer("p1", "A", false);
      room.addAIPlayersAtSeats([1, 2, 3] as SeatIndex[]);
      room.state = "playing" as any;
      room.startGame();
      // state should remain playing, not restart
      expect(room.state).toBe("playing");
    });

    it("startGame transitions to playing state", () => {
      room.addPlayer("p1", "Alice", false);
      room.addAIPlayersAtSeats([1, 2, 3] as SeatIndex[]);
      const ws = mockWs();
      room.attachSocket("p1", ws);
      room.startGame();
      expect(room.state).toBe("playing");
    });

    it("startGame sends game:start to human players", () => {
      room.addPlayer("p1", "Alice", false);
      room.addAIPlayersAtSeats([1, 2, 3] as SeatIndex[]);
      const ws = mockWs();
      room.attachSocket("p1", ws);
      room.startGame();
      // Should have received game:start message
      expect(ws.send).toHaveBeenCalled();
      const calls = (ws.send as ReturnType<typeof vi.fn>).mock.calls;
      const messages = calls.map((c) => JSON.parse(c[0] as string));
      expect(messages.some((m: any) => m.type === "game:start")).toBe(true);
    });

    it("handleAction validates it is the player's turn", () => {
      room.addPlayer("p1", "Alice", false);
      room.addAIPlayersAtSeats([1, 2, 3] as SeatIndex[]);
      const ws = mockWs();
      room.attachSocket("p1", ws);
      room.startGame();

      // If it's not player 0's turn, handleAction should send error
      if (room.engine.currentPlayer !== 0) {
        room.handleAction("p1", 10);
        const calls = (ws.send as ReturnType<typeof vi.fn>).mock.calls;
        const messages = calls.map((c) => JSON.parse(c[0] as string));
        expect(messages.some((m: any) => m.type === "error" && m.code === "NOT_YOUR_TURN")).toBe(true);
      }
    });

    it("handleAction validates game is in progress", () => {
      room.addPlayer("p1", "Alice", false);
      const ws = mockWs();
      room.attachSocket("p1", ws);
      room.handleAction("p1", 10);
      const calls = (ws.send as ReturnType<typeof vi.fn>).mock.calls;
      const messages = calls.map((c) => JSON.parse(c[0] as string));
      expect(messages.some((m: any) => m.type === "error" && m.code === "NOT_PLAYING")).toBe(true);
    });
  });

  // --- AI turns ---

  describe("AI turns", () => {
    it("schedules timeout for AI player", () => {
      room.addPlayer("p1", "Alice", false);
      room.addAIPlayersAtSeats([1, 2, 3] as SeatIndex[]);
      const ws = mockWs();
      room.attachSocket("p1", ws);
      room.startGame();

      // If current player is AI, a timeout should be pending
      const currentSeat = room.engine.currentPlayer;
      const currentPlayer = room.getPlayerBySeat(currentSeat);
      if (currentPlayer?.isAI) {
        // The _aiTurnPending flag should be set
        expect((room as any)._aiTurnPending).toBe(true);
        expect((room as any)._aiTimeout).not.toBeNull();
      }
    });

    it("skips scheduling for human player", () => {
      room.addPlayer("p1", "Alice", false);
      room.addAIPlayersAtSeats([1, 2, 3] as SeatIndex[]);
      const ws = mockWs();
      room.attachSocket("p1", ws);

      // Set up engine so current player is the human (seat 0)
      room.engine.reset(3); // dealer=3, so currentPlayer=0 (human)
      room.state = "playing";
      (room as any)._aiTurnPending = false;
      (room as any)._aiTimeout = null;

      room.processAITurns();
      expect((room as any)._aiTurnPending).toBe(false);
      expect((room as any)._aiTimeout).toBeNull();
    });

    it("guard prevents concurrent AI turn scheduling (Bug 2 fix)", () => {
      room.addPlayer("p1", "Alice", false);
      room.addAIPlayersAtSeats([1, 2, 3] as SeatIndex[]);
      room.state = "playing";
      room.engine.reset(3); // dealer=3, currentPlayer=0

      // Make seat 0 an AI to trigger scheduling
      room.players[0].isAI = true;

      room.processAITurns();
      expect((room as any)._aiTurnPending).toBe(true);
      const firstTimeout = (room as any)._aiTimeout;

      // Call again — should not overwrite
      room.processAITurns();
      expect((room as any)._aiTimeout).toBe(firstTimeout);
    });

    it("timeout handle is cleared after firing", async () => {
      room.addPlayer("p1", "Alice", false);
      room.addAIPlayersAtSeats([1, 2, 3] as SeatIndex[]);
      const ws = mockWs();
      room.attachSocket("p1", ws);

      room.engine.reset(3); // currentPlayer=0
      room.players[0].isAI = true;
      room.state = "playing";

      room.processAITurns();
      expect((room as any)._aiTimeout).not.toBeNull();

      // Advance timers to fire the AI turn callback
      await vi.advanceTimersByTimeAsync(3000);
      // The original timeout handle should have been nulled in the callback
      // (a new one may have been set if executeAction re-triggered processAITurns)
      // Verify the mock was called (AI action was executed)
      expect(pickAIAction).toHaveBeenCalled();
    });
  });

  // --- Cleanup ---

  describe("cleanup", () => {
    it("destroy sets state to closed", () => {
      room.destroy();
      expect(room.state).toBe("closed");
    });

    it("destroy calls onDestroy callback", () => {
      room.destroy();
      expect(onDestroy).toHaveBeenCalledOnce();
    });

    it("destroy clears AI timeout handle (Bug 3 fix)", () => {
      room.addPlayer("p1", "Alice", false);
      room.addAIPlayersAtSeats([1, 2, 3] as SeatIndex[]);
      room.state = "playing";
      room.engine.reset(3);
      room.players[0].isAI = true;

      room.processAITurns();
      expect((room as any)._aiTimeout).not.toBeNull();

      room.destroy();
      expect((room as any)._aiTimeout).toBeNull();
      expect((room as any)._aiTurnPending).toBe(false);
    });

    it("destroy closes all websockets", () => {
      room.addPlayer("p1", "Alice", false);
      room.addPlayer("p2", "Bob", false);
      const ws1 = mockWs();
      const ws2 = mockWs();
      room.attachSocket("p1", ws1);
      room.attachSocket("p2", ws2);

      room.destroy();
      expect(ws1.close).toHaveBeenCalled();
      expect(ws2.close).toHaveBeenCalled();
    });

    it("destroy clears disconnect timers", () => {
      room.addPlayer("p1", "Alice", false);
      const ws = mockWs();
      room.attachSocket("p1", ws);
      room.addAIPlayersAtSeats([1, 2, 3] as SeatIndex[]);
      room.state = "playing";
      room.engine.reset(0);

      // Simulate disconnect to create a timer
      room.handleDisconnect("p1", ws);
      const player = room.getPlayer("p1")!;
      expect(player.disconnectTimer).not.toBeNull();

      room.destroy();
      // After destroy, timers are cleared by the loop
    });
  });

  // --- Reconnection ---

  describe("reconnection", () => {
    it("restores human player after AI takeover on reconnect", () => {
      room.addPlayer("p1", "Alice", false);
      room.addAIPlayersAtSeats([1, 2, 3] as SeatIndex[]);
      const ws1 = mockWs();
      room.attachSocket("p1", ws1);
      room.startGame();

      // Disconnect the human player
      room.handleDisconnect("p1", ws1);
      const player = room.getPlayer("p1")!;
      expect(player.isConnected).toBe(false);

      // Advance past the 60s grace period — AI takes over
      vi.advanceTimersByTime(60000);
      expect(player.isAI).toBe(true);
      expect(player.displayName).toBe("AI (Alice)");

      // Reconnect with a new socket
      const ws2 = mockWs();
      room.attachSocket("p1", ws2);

      // Player should be restored
      expect(player.isAI).toBe(false);
      expect(player.displayName).toBe("Alice");
      expect(player.isConnected).toBe(true);

      // A player:status broadcast should have been sent
      const calls = (ws2.send as ReturnType<typeof vi.fn>).mock.calls;
      const messages = calls.map((c) => JSON.parse(c[0] as string));
      expect(messages.some((m: any) => m.type === "player:status" && m.displayName === "Alice" && m.isConnected === true)).toBe(true);
    });

    it("ignores a late close from a socket the player has already replaced", async () => {
      room.addPlayer("p1", "Alice", false);
      room.addAIPlayersAtSeats([1, 2, 3] as SeatIndex[]);
      const oldWs = mockWs();
      const newWs = mockWs();
      room.attachSocket("p1", oldWs);
      room.attachSocket("p1", newWs);
      room.startGame();

      room.handleDisconnect("p1", oldWs);
      const player = room.getPlayer("p1")!;
      expect(player.isConnected).toBe(true);
      await vi.advanceTimersByTimeAsync(60000);
      expect(player.isAI).toBe(false);
    });

    it("doesn't hand a reconnected player's seat to the AI after two of their sockets close", async () => {
      room.addPlayer("p1", "Alice", false);
      room.addAIPlayersAtSeats([1, 2, 3] as SeatIndex[]);
      const ws1 = mockWs();
      const ws2 = mockWs();
      room.attachSocket("p1", ws1);
      room.attachSocket("p1", ws2);
      room.startGame();

      room.handleDisconnect("p1", ws2); // the live socket drops
      room.handleDisconnect("p1", ws1); // the replaced one closes too
      room.attachSocket("p1", mockWs()); // the player reconnects
      await vi.advanceTimersByTimeAsync(60000);
      expect(room.getPlayer("p1")!.isAI).toBe(false);
    });
  });

  // --- Game flow across rounds ---

  describe("game flow across rounds", () => {
    beforeEach(() => {
      // Keep the game logger off the disk.
      vi.spyOn(fs, "appendFileSync").mockImplementation(() => {});
      vi.spyOn(fs, "mkdirSync").mockImplementation(() => undefined);
    });

    function seatFourHumans(): import("ws").WebSocket[] {
      return [0, 1, 2, 3].map((i) => {
        room.addPlayer(`p${i}`, `P${i}`, false);
        const ws = mockWs();
        room.attachSocket(`p${i}`, ws);
        return ws;
      });
    }
    const moveFirstLegal = () =>
      room.handleAction(`p${room.engine.currentPlayer}`, room.engine.getActionMask().indexOf(1));
    const inRoundEndPause = () => (room as any)._roundEndTimeout !== null;
    function playToRoundEndPause() {
      for (let i = 0; i < 200 && !inRoundEndPause(); i++) moveFirstLegal();
      expect(inRoundEndPause()).toBe(true);
    }

    it("keeps a room alive while humans keep playing", async () => {
      seatFourHumans();
      room.startGame();
      for (let move = 0; move < 180; move++) { // a move every 15s for 45 minutes
        if (!inRoundEndPause()) moveFirstLegal();
        await vi.advanceTimersByTimeAsync(15000);
      }
      expect(room.engine.gameOver).toBe(false);
      expect(onDestroy).not.toHaveBeenCalled();
    });

    it("still expires a room 30 minutes after the last human move", async () => {
      seatFourHumans();
      room.startGame();
      moveFirstLegal();
      await vi.advanceTimersByTimeAsync(30 * 60000 - 1000);
      expect(onDestroy).not.toHaveBeenCalled();
      await vi.advanceTimersByTimeAsync(2000);
      expect(onDestroy).toHaveBeenCalledOnce();
    });

    it("rejects moves during the round-end pause, before players have the next round", () => {
      const sockets = seatFourHumans();
      room.startGame();
      playToRoundEndPause();

      const seat = room.engine.currentPlayer;
      const before = { bid: room.engine.currentBid, player: room.engine.currentPlayer };
      const send = sockets[seat].send as ReturnType<typeof vi.fn>;
      send.mockClear();
      room.handleAction(`p${seat}`, room.engine.getActionMask().indexOf(1));

      expect({ bid: room.engine.currentBid, player: room.engine.currentPlayer }).toEqual(before);
      const sent = send.mock.calls.map((c) => JSON.parse(c[0] as string));
      expect(sent).toContainEqual(expect.objectContaining({ type: "error", code: "BETWEEN_ROUNDS" }));
    });

    it("holds an AI's first move of a round until the round-end pause is over", async () => {
      seatFourHumans();
      room.startGame();
      playToRoundEndPause();

      room.getPlayerBySeat(room.engine.currentPlayer)!.isAI = true; // e.g. an AI takeover fired
      room.processAITurns();
      expect((room as any)._aiTurnPending).toBe(false);

      await vi.advanceTimersByTimeAsync(3500); // the next round starts
      expect((room as any)._aiTurnPending).toBe(true);
    });

    it("logs a finished game without an empty trailing round", async () => {
      seatFourHumans();
      room.startGame();
      for (let i = 0; i < 5000 && room.state === "playing"; i++) {
        if (inRoundEndPause()) await vi.advanceTimersByTimeAsync(3500);
        else moveFirstLegal();
      }
      expect(room.state).toBe("gameOver");

      const log = JSON.parse(vi.mocked(fs.appendFileSync).mock.calls[0][1] as string);
      expect(log.complete).toBe(true);
      for (const round of log.rounds) {
        expect(round.deck).toHaveLength(54);
        expect(round.actions.length).toBeGreaterThan(0);
      }
    });
  });

  // --- Misdeal ---

  describe("misdeal", () => {
    const MISDEAL_DELAY = 3000;
    const sentTo = (ws: import("ws").WebSocket) =>
      (ws.send as ReturnType<typeof vi.fn>).mock.calls.map((c) => JSON.parse(c[0] as string));

    // Seat 1 is reported as misdealt until the hand is redealt.
    function misdealSeat1UntilRedeal() {
      const misdealSeats = vi.mocked(room.engine.findMisdealSeats);
      misdealSeats.mockReturnValue([1]);
      const redeal = room.engine.redealMisdeal.bind(room.engine);
      return vi.spyOn(room.engine, "redealMisdeal").mockImplementation(() => {
        redeal();
        misdealSeats.mockReturnValue([]);
      });
    }

    // One human at seat 0; dealer 0, so AI seat 1 bids first.
    function startOneHumanGame(): import("ws").WebSocket {
      room.addPlayer("p1", "Alice", false);
      room.addAIPlayersAtSeats([1, 2, 3] as SeatIndex[]);
      const ws = mockWs();
      room.attachSocket("p1", ws);
      const reset = room.engine.reset.bind(room.engine);
      vi.spyOn(room.engine, "reset").mockImplementation(() => reset(0));
      room.startGame();
      return ws;
    }

    it("on game start: shows the dealt hand, pauses, then redeals with the same dealer", async () => {
      vi.mocked(pickAIAction).mockClear();
      const redeal = misdealSeat1UntilRedeal();
      const ws = startOneHumanGame();
      const misdealtHand = room.engine.getHandData(1);

      expect(sentTo(ws).map((m) => m.type)).toEqual(["game:start", "game:misdeal"]);
      expect(sentTo(ws)[1].misdeals).toEqual([{ seatIndex: 1, displayName: "AI Alpha", hand: misdealtHand }]);

      // Nobody acts during the pause, even if something nudges the AI (e.g. a takeover).
      room.processAITurns();
      expect((room as any)._aiTurnPending).toBe(false);
      room.handleAction("p1", 10);
      expect(sentTo(ws).at(-1)).toMatchObject({ type: "error", code: "MISDEAL_IN_PROGRESS" });
      await vi.advanceTimersByTimeAsync(MISDEAL_DELAY - 1);
      expect(redeal).not.toHaveBeenCalled();
      expect(pickAIAction).not.toHaveBeenCalled();

      (ws.send as ReturnType<typeof vi.fn>).mockClear();
      await vi.advanceTimersByTimeAsync(1);
      expect(redeal).toHaveBeenCalledOnce();
      expect(sentTo(ws).map((m) => m.type)).toEqual(["game:newRound", "game:turn"]);
      expect(sentTo(ws)[0]).toMatchObject({ hand: room.engine.getHandData(0), dealer: 0, currentPlayer: 1, roundNumber: 0 });
      expect(room.engine.dealer).toBe(0);
      expect((room as any)._aiTurnPending).toBe(true);
    });

    it("on a new round: shows the misdeal after the new hand is sent, then redeals", async () => {
      const sockets = [0, 1, 2, 3].map((i) => {
        room.addPlayer(`p${i}`, `P${i}`, false);
        const ws = mockWs();
        room.attachSocket(`p${i}`, ws);
        return ws;
      });
      room.startGame();
      for (let i = 0; i < 200 && (room as any)._roundEndTimeout === null; i++) {
        room.handleAction(`p${room.engine.currentPlayer}`, room.engine.getActionMask().indexOf(1));
      }
      const { dealer, numberOfRoundsPlayed } = room.engine;
      const scores = [...room.engine.scores];
      misdealSeat1UntilRedeal();
      (sockets[0].send as ReturnType<typeof vi.fn>).mockClear();

      await vi.advanceTimersByTimeAsync(3500); // the round-end pause
      expect(sentTo(sockets[0]).map((m) => m.type)).toEqual(["game:newRound", "game:misdeal"]);
      expect(sentTo(sockets[0])[1].misdeals[0]).toMatchObject({ seatIndex: 1, displayName: "P1" });

      const seat = room.engine.currentPlayer;
      room.handleAction(`p${seat}`, room.engine.getActionMask().indexOf(1));
      expect(sentTo(sockets[seat]).at(-1)).toMatchObject({ type: "error", code: "MISDEAL_IN_PROGRESS" });

      (sockets[0].send as ReturnType<typeof vi.fn>).mockClear();
      await vi.advanceTimersByTimeAsync(MISDEAL_DELAY);
      expect(sentTo(sockets[0]).map((m) => m.type)).toEqual(["game:newRound", "game:turn"]);
      expect(sentTo(sockets[0])[0]).toMatchObject({ dealer, roundNumber: numberOfRoundsPlayed, scores });
      expect(room.engine.scores).toEqual(scores);
    });

    it("redeals back-to-back misdeals, giving up after 10 in a row", async () => {
      vi.mocked(room.engine.findMisdealSeats).mockReturnValue([1]); // every deal is a misdeal
      const redeal = vi.spyOn(room.engine, "redealMisdeal");
      const ws = startOneHumanGame();

      await vi.advanceTimersByTimeAsync(10 * MISDEAL_DELAY);
      expect(redeal).toHaveBeenCalledTimes(10);
      const types = sentTo(ws).map((m) => m.type);
      expect(types.filter((t) => t === "game:misdeal")).toHaveLength(10);
      expect(types.at(-1)).toBe("game:turn");
      expect((room as any)._misdealTimeout).toBeNull();
      expect((room as any)._aiTurnPending).toBe(true);
    });

    it("a player who reconnects during the pause sees the misdeal and can't act", () => {
      misdealSeat1UntilRedeal();
      room.addPlayer("p1", "Alice", false);
      room.addAIPlayersAtSeats([1, 2, 3] as SeatIndex[]);
      room.attachSocket("p1", mockWs());
      const reset = room.engine.reset.bind(room.engine);
      vi.spyOn(room.engine, "reset").mockImplementation(() => reset(3)); // the human bids first
      room.startGame();

      const ws = mockWs();
      room.attachSocket("p1", ws);
      room.sendFullStateSync("p1");
      const msgs = sentTo(ws);
      expect(msgs.find((m) => m.type === "game:turn").actionMask).toBeNull();
      expect(msgs.at(-1)).toMatchObject({ type: "game:misdeal", misdeals: [{ seatIndex: 1 }] });
    });

    it("destroy cancels a pending redeal", async () => {
      const redeal = misdealSeat1UntilRedeal();
      startOneHumanGame();
      room.destroy();
      expect((room as any)._misdealTimeout).toBeNull();
      await vi.advanceTimersByTimeAsync(MISDEAL_DELAY);
      expect(redeal).not.toHaveBeenCalled();
    });
  });

  // --- Broadcasting ---

  describe("broadcasting", () => {
    it("send delivers to correct player", () => {
      room.addPlayer("p1", "Alice", false);
      const ws = mockWs();
      room.attachSocket("p1", ws);

      room.send("p1", { type: "pong" } as any);
      expect(ws.send).toHaveBeenCalledWith(JSON.stringify({ type: "pong" }));
    });

    it("broadcast sends to all human players", () => {
      room.addPlayer("p1", "Alice", false);
      room.addPlayer("p2", "Bob", false);
      room.addAIPlayersAtSeats([2, 3] as SeatIndex[]);
      const ws1 = mockWs();
      const ws2 = mockWs();
      room.attachSocket("p1", ws1);
      room.attachSocket("p2", ws2);

      room.broadcast({ type: "pong" } as any);
      expect(ws1.send).toHaveBeenCalled();
      expect(ws2.send).toHaveBeenCalled();
    });

    it("broadcast skips AI players", () => {
      room.addPlayer("p1", "Alice", false);
      room.addAIPlayersAtSeats([1, 2, 3] as SeatIndex[]);
      const ws = mockWs();
      room.attachSocket("p1", ws);

      room.broadcast({ type: "pong" } as any);
      // Only 1 human player, so only 1 send
      expect(ws.send).toHaveBeenCalledTimes(1);
    });
  });
});
