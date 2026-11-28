import { readFile } from "node:fs/promises";
import { BYTES_PER_SECOND, detectSilences, measureMeanVolume, readWavSlice, silenceThresholds, throwIfAborted, type WavInfo } from "../audio.js";
import { mergePieces, planChunks, speechSecIn, trimToSpeech, type ChunkPlan, type RelativeSegment, type SilenceSpan } from "../chunking.js";
import type { TranscriptGap, TranscriptSegment } from "../types.js";
import { ProviderError } from "./http.js";

/** What every engine is handed: the extracted 16 kHz mono WAV and a way to find its silences. */
export interface AudioInput {
  wavPath: string;
  info: WavInfo;
  /** Silence spans (pauses to cut at, and to trim segment edges), computed once on first use. */ 
  silences: () => Promise<SilenceSpan[]>;
  /**
   * Spans quiet enough that no speech can be in them, a much stricter test
   * than `silences`. A piece is skipped only when these cover it. Absent:
   * nothing is skipped.
   */
  noSpeech?: () => Promise<SilenceSpan[]>;
  /** Whether the recording as a whole is quiet (see silenceThresholds). Absent: not quiet. */
  quiet?: () => Promise<boolean>;
  signal?: AbortSignal;
  /** 0..1 over the transcription stage. */
  onProgress?: (fraction: number) => void;
}

/**
 * The AudioInput for an extracted WAV. Both silence lists are computed at
 * most once, with thresholds that follow the recording's own loudness, so
 * quiet speech is not taken for silence.
 */
export function audioInputFor(wavPath: string, info: WavInfo, signal?: AbortSignal, onProgress?: (fraction: number) => void): AudioInput {
  type Levels = ReturnType<typeof silenceThresholds>;
  let levels: Promise<Levels> | null = null;
  const thresholds = () => (levels ??= measureMeanVolume(wavPath, signal).then(silenceThresholds));
  const at = (pick: (t: Levels) => number) => {
    let spans: Promise<SilenceSpan[]> | null = null;
    return () =>
      (spans ??= thresholds()
        .then((t) => detectSilences(wavPath, signal, info.durationSec, pick(t)))
        .then((list) => list.map((x) => ({ startSec: x.startSec, endSec: Math.min(x.endSec, info.durationSec) }))));
  };
  return {
    wavPath,
    info,
    signal,
    silences: at((t) => t.splitDb),
    noSpeech: at((t) => t.skipDb),
    quiet: () => thresholds().then((t) => t.quiet),
    onProgress,
  };
}

export interface EngineOutput {
  segments: TranscriptSegment[];
  engine: string;
  language?: string;
  gaps: TranscriptGap[];
}

export interface PieceOutput {
  segments: RelativeSegment[];
  language?: string;
}

export interface ChunkLimits {
  targetSec: number;
  maxSec: number;
}

/** Longest WAV (header included) that fits in `maxBytes`. */
export function maxSecForBytes(maxBytes: number): number {
  return Math.floor((maxBytes - 44) / BYTES_PER_SECOND);
}

/** A piece with less speech than this (outside `noSpeech` spans) is not sent. */
export const MIN_SPEECH_SEC = 0.3;

export const NO_SPEECH_GAP_REASON = "no speech detected";

/**
 * Of a multi-piece plan, the pieces with no speech, which are not sent.
 *
 * - "strict" (Parakeet, which says nothing over noise): only pieces that the
 *   strict `noSpeech` spans cover.
 * - "invents" (Whisper and the hosted providers, which turn fan noise into
 *   "Thank you."): also pieces the ordinary `silences` cover, unless the
 *   recording is quiet, where those spans could hide speech.
 *
 * A recording that is one piece is always transcribed.
 */
export async function piecesWithoutSpeech(input: AudioInput, plan: ChunkPlan[], engine: "strict" | "invents"): Promise<Set<number>> {
  if (plan.length <= 1) return new Set();
  let spans: SilenceSpan[] | null = null;
  if (engine === "invents" && !(await input.quiet?.())) spans = await input.silences();
  else if (input.noSpeech) spans = await input.noSpeech();
  if (!spans) return new Set();
  const quiet = spans;
  return new Set(
    plan.filter((p) => speechSecIn(quiet, p.extractStartSec, p.extractStartSec + p.extractDurSec) < MIN_SPEECH_SEC).map((p) => p.index),
  );
}

/** The part of the timeline a piece owns, as a gap. */
export function pieceGap(p: ChunkPlan, reason: string): TranscriptGap {
  const start = Math.max(p.keepStartSec, p.extractStartSec);
  const end = Math.min(p.keepEndSec, p.extractStartSec + p.extractDurSec);
  return { startMs: Math.round(start * 1000), endMs: Math.round(end * 1000), reason };
}

/**
 * HTTP statuses that mean a setting is wrong (the key, the endpoint or model,
 * the upload size), so every later piece would fail the same way and the run
 * stops at once. Any other failed piece is a gap and the run goes on; 400, 402
 * and 429 are among those, since each can hit one piece (audio the provider
 * refuses, a quota that runs out mid-way) while the pieces already done are
 * worth keeping. If they hit every piece, the run still rejects (see below).
 */
export const STOP_RUN_STATUSES: ReadonlySet<number> = new Set([401, 403, 404, 413]);

/**
 * How many pieces in a row may fail without any HTTP answer (host unreachable,
 * timeout, connection cut) before the rest are left unsent. Each such failure
 * can take minutes to arrive, and three in a row mean the connection or host is
 * down rather than one piece being bad. The unsent pieces become gaps, so the
 * finished ones are kept.
 */
export const MAX_CONSECUTIVE_NO_ANSWER = 3;

/**
 * Whether a failed piece is only that piece's problem. Only a ProviderError
 * qualifies: a cancel, a status that points at a wrong setting, and anything
 * that is not a provider failure (a bug in this code, a disk error reading the
 * piece) must not be turned into a quiet gap.
 */
export function isPieceFailure(err: unknown): err is ProviderError {
  return err instanceof ProviderError && !(err.status !== undefined && STOP_RUN_STATUSES.has(err.status));
}

/**
 * Send the audio to a provider in pieces small enough for its upload limit,
 * cut in silences, one piece at a time, and merge the results. A piece with
 * no speech at all is not sent and is reported as a gap.
 *
 * A piece the provider fails on (a 5xx, a timeout, a cut-off or badly shaped
 * answer) is also a gap, with the reason, and the other pieces still count,
 * as with the on-device engine. The run rejects instead on cancel, on a status
 * in STOP_RUN_STATUSES, and, with the first error, when every piece that was
 * sent failed. After MAX_CONSECUTIVE_NO_ANSWER failures in a row with no HTTP
 * answer, the pieces not yet sent are reported as gaps without being sent.
 * ProviderError messages carry no key and no response body, so the gap reason
 * is safe to show.
 */
export async function runInPieces(
  input: AudioInput,
  limits: ChunkLimits,
  run: (wav: Buffer, durSec: number) => Promise<PieceOutput>,
): Promise<{ segments: TranscriptSegment[]; language?: string; gaps: TranscriptGap[] }> {
  const total = input.info.durationSec;
  const silences = total > limits.maxSec ? await input.silences() : [];
  const plan = planChunks(silences, total, { targetSec: limits.targetSec, maxSec: limits.maxSec, overlapSec: 0, minSec: Math.min(15, limits.targetSec / 2) });
  const skip = await piecesWithoutSpeech(input, plan, "invents");
  const pieces: Array<{ plan: (typeof plan)[number]; segments: RelativeSegment[] }> = [];
  const gaps: TranscriptGap[] = [];
  let language: string | undefined;
  let firstError: ProviderError | undefined;
  let noAnswerInARow = 0;
  let unsentReason: string | undefined;
  for (const [i, p] of plan.entries()) {
    throwIfAborted(input.signal);
    if (skip.has(p.index)) {
      gaps.push(pieceGap(p, NO_SPEECH_GAP_REASON));
      input.onProgress?.((i + 1) / plan.length);
      continue;
    }
    if (unsentReason) {
      gaps.push(pieceGap(p, unsentReason));
      input.onProgress?.((i + 1) / plan.length);
      continue;
    }
    const wav =
      plan.length === 1 ? await readFile(input.wavPath) : await readWavSlice(input.wavPath, input.info, p.extractStartSec, p.extractDurSec);
    try {
      const out = await run(wav, p.extractDurSec);
      language ??= out.language;
      pieces.push({ plan: p, segments: out.segments });
      noAnswerInARow = 0;
    } catch (err) {
      // A cancel, a wrong setting or a bug is not this piece's problem alone.
      if (input.signal?.aborted || !isPieceFailure(err)) throw err;
      firstError ??= err;
      gaps.push(pieceGap(p, `could not transcribe this part: ${err.message}`));
      noAnswerInARow = err.status === undefined ? noAnswerInARow + 1 : 0;
      if (noAnswerInARow >= MAX_CONSECUTIVE_NO_ANSWER) {
        unsentReason = `not sent: ${noAnswerInARow} parts in a row got no answer from ${err.provider}`;
      }
    }
    input.onProgress?.((i + 1) / plan.length);
  }
  // Every piece that was sent failed (a failure is only recorded for a sent piece):
  // the problem is not one piece's, so reject with the first error.
  if (firstError && pieces.length === 0) throw firstError;
  return { segments: mergePieces(pieces), language, gaps };
}

/** A provider that only returned plain text: one segment over the speech in the piece. */
export function wholePieceSegment(text: string, durSec: number, silences: SilenceSpan[] = []): RelativeSegment[] {
  const t = text.trim();
  if (!t) return [];
  const span = trimToSpeech(silences, 0, durSec);
  return [{ start: span.startSec, end: Math.max(span.endSec, span.startSec), text: t }];
}

export function finiteNumber(v: unknown): number | undefined {
  return typeof v === "number" && Number.isFinite(v) ? v : undefined;
}
