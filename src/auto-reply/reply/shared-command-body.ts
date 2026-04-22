import type { SessionEntry } from "../../config/sessions/types.js";
import type { OpenClawConfig } from "../../config/types.openclaw.js";
import { resolveEnvelopeFormatOptions } from "../envelope.js";
import type { MsgContext, TemplateContext } from "../templating.js";
import { normalizeThinkLevel, supportsXHighThinking, type ThinkLevel } from "../thinking.js";
import { applySessionHints } from "./body.js";
import { buildInboundUserContextPrefix } from "./inbound-meta.js";
import { buildReplyPromptBodies } from "./prompt-prelude.js";
import { buildBareSessionResetPrompt } from "./session-reset-prompt.js";

export async function buildSharedCommandBody(params: {
  cfg: OpenClawConfig;
  ctx: MsgContext;
  sessionCtx: TemplateContext;
  abortedLastRun: boolean;
  sessionEntry?: SessionEntry;
  sessionStore?: Record<string, SessionEntry>;
  sessionKey: string;
  storePath?: string;
  abortKey?: string;
  isNewSession: boolean;
  provider: string;
  model: string;
  resolvedThinkLevel?: ThinkLevel;
}): Promise<{ commandBody: string; detectedThinkLevel?: ThinkLevel }> {
  const baseBody = params.sessionCtx.BodyStripped ?? params.sessionCtx.Body ?? "";
  const rawBodyTrimmed = (
    params.ctx.CommandBody ??
    params.ctx.RawBody ??
    params.ctx.Body ??
    ""
  ).trim();
  const baseBodyTrimmedRaw = baseBody.trim();
  const isBareNewOrReset = rawBodyTrimmed === "/new" || rawBodyTrimmed === "/reset";
  const isBareSessionReset =
    params.isNewSession &&
    ((baseBodyTrimmedRaw.length === 0 && rawBodyTrimmed.length > 0) || isBareNewOrReset);
  const baseBodyFinal = isBareSessionReset ? buildBareSessionResetPrompt(params.cfg) : baseBody;
  const envelopeOptions = resolveEnvelopeFormatOptions(params.cfg);
  const inboundUserContext = buildInboundUserContextPrefix(
    params.isNewSession
      ? {
          ...params.sessionCtx,
          ...(params.sessionCtx.ThreadHistoryBody?.trim()
            ? { InboundHistory: undefined, ThreadStarterBody: undefined }
            : {}),
        }
      : { ...params.sessionCtx, ThreadStarterBody: undefined },
    envelopeOptions,
  );
  const baseBodyForPrompt = isBareSessionReset
    ? baseBodyFinal
    : [inboundUserContext, baseBodyFinal].filter(Boolean).join("\n\n");
  const effectiveBaseBody = baseBodyForPrompt.trim()
    ? baseBodyForPrompt
    : "[User sent media without caption]";
  const prefixedBodyBase = await applySessionHints({
    baseBody: effectiveBaseBody,
    abortedLastRun: params.abortedLastRun,
    sessionEntry: params.sessionEntry,
    sessionStore: params.sessionStore,
    sessionKey: params.sessionKey,
    storePath: params.storePath,
    abortKey: params.abortKey,
  });
  const threadStarterBody = params.ctx.ThreadStarterBody?.trim();
  const threadHistoryBody = params.ctx.ThreadHistoryBody?.trim();
  const threadContextNote = threadHistoryBody
    ? `[Thread history - for context]\n${threadHistoryBody}`
    : threadStarterBody
      ? `[Thread starter - for context]\n${threadStarterBody}`
      : undefined;
  let { prefixedCommandBody: commandBody } = buildReplyPromptBodies({
    ctx: params.ctx,
    sessionCtx: params.sessionCtx,
    effectiveBaseBody,
    prefixedBody: prefixedBodyBase,
    threadContextNote,
  });
  let detectedThinkLevel: ThinkLevel | undefined;
  if (!params.resolvedThinkLevel && commandBody) {
    const parts = commandBody.split(/\s+/);
    const maybeLevel = normalizeThinkLevel(parts[0]);
    if (
      maybeLevel &&
      (maybeLevel !== "xhigh" || supportsXHighThinking(params.provider, params.model))
    ) {
      detectedThinkLevel = maybeLevel;
      commandBody = parts.slice(1).join(" ").trim();
    }
  }
  return { commandBody, detectedThinkLevel };
}
