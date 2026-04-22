import crypto from "node:crypto";
import os from "node:os";
import path from "node:path";
import { resolveLocalFirstConfig } from "../../agents/agent-scope.js";
import { resolveModelRefFromString, type ModelAliasIndex } from "../../agents/model-selection.js";
import { runEmbeddedPiAgent } from "../../agents/pi-embedded.js";
import { buildWorkspaceSkillSnapshot, type SkillSnapshot } from "../../agents/skills.js";
import type { OpenClawConfig } from "../../config/config.js";
import { createSubsystemLogger } from "../../logging/subsystem.js";

type LocalFirstRule = {
  skill: string;
  description?: string;
  match: string[];
};

export type LocalFirstRouteDecision =
  | {
      kind: "cloud";
      reason: string;
    }
  | {
      kind: "local";
      reason: string;
      skillFilter?: string[];
      provider: string;
      model: string;
      routedByModel: boolean;
    };

type ResolveLocalFirstRouteParams = {
  cfg: OpenClawConfig;
  agentId: string;
  agentDir: string;
  workspaceDir: string;
  defaultProvider: string;
  aliasIndex: ModelAliasIndex;
  body: string;
  opts?: {
    isHeartbeat?: boolean;
    images?: unknown[];
    skillFilter?: string[];
    fullContext?: string;
  };
};

const EMPTY_SKILLS_SNAPSHOT: SkillSnapshot = {
  prompt: "",
  skills: [],
  resolvedSkills: [],
};
const log = createSubsystemLogger("reply/local-first");

const DEFAULT_ROUTER_TIMEOUT_SECONDS = 12;
const DEFAULT_MAX_INPUT_CHARS = 1200;
const DEFAULT_MAX_CANDIDATE_SKILLS = 3;
type ResolvedLocalFirstConfig = NonNullable<
  NonNullable<NonNullable<OpenClawConfig["agents"]>["defaults"]>["localFirst"]
>;

function normalizeRule(rule: LocalFirstRule): LocalFirstRule | null {
  const skill = rule.skill?.trim();
  const match = Array.isArray(rule.match)
    ? rule.match.map((entry) => String(entry).trim()).filter(Boolean)
    : [];
  if (!skill || match.length === 0) {
    return null;
  }
  const description = typeof rule.description === "string" ? rule.description.trim() : "";
  return {
    skill,
    match,
    description: description || undefined,
  };
}

function intersectSkillFilters(base?: string[], requested?: string[]): string[] | undefined {
  if (!base && !requested) {
    return undefined;
  }
  if (!base) {
    return requested;
  }
  if (!requested) {
    return base;
  }
  if (base.length === 0 || requested.length === 0) {
    return [];
  }
  const requestedSet = new Set(requested);
  return base.filter((entry) => requestedSet.has(entry));
}

function extractText(payloads?: Array<{ text?: string }>): string {
  return (payloads ?? [])
    .map((payload) => payload.text?.trim())
    .filter((entry): entry is string => Boolean(entry))
    .join("\n")
    .trim();
}

function extractJsonObject(text: string): Record<string, unknown> | null {
  const trimmed = text.trim();
  const candidates = [trimmed];
  const fencedMatch = trimmed.match(/```(?:json)?\s*([\s\S]+?)```/i);
  if (fencedMatch?.[1]) {
    candidates.unshift(fencedMatch[1].trim());
  }
  const objectMatch = trimmed.match(/\{[\s\S]*\}/);
  if (objectMatch?.[0]) {
    candidates.push(objectMatch[0]);
  }
  for (const candidate of candidates) {
    try {
      const parsed = JSON.parse(candidate);
      if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
        return parsed as Record<string, unknown>;
      }
    } catch {
      // ignore malformed candidates
    }
  }
  return null;
}

function buildRouterPrompt(params: {
  body: string;
  capabilityPrompt?: string;
  fullContext?: string;
  strategy: "hybrid" | "model_only";
}): string {
  const capabilityPrompt = params.capabilityPrompt?.trim();
  const fullContext = params.fullContext?.trim();
  return [
    fullContext || params.body,
    "",
    "Routing task:",
    "Decide whether the request should run on the local executor or the cloud model.",
    'Return JSON only: {"decision":"local"|"cloud","confidence":0..1,"reason":"..."}',
    "Choose local only when the request is within the configured local capabilities and is suitable for a local tool-using run.",
    "Choose cloud when the request exceeds local capabilities, is ambiguous, open-ended, multi-domain, long-form, or otherwise better handled remotely.",
    params.strategy === "hybrid"
      ? "The request has already passed a rule-based prefilter. You only need to decide whether it should still run locally."
      : "Use the configured local capabilities below to decide whether this request should run locally.",
    capabilityPrompt
      ? ""
      : "No capability prompt is configured. Prefer cloud unless the request is clearly suitable for local execution.",
    ...(capabilityPrompt ? ["Configured local capabilities:", capabilityPrompt, ""] : []),
  ].join("\n");
}

function selectCandidateRules(params: {
  body: string;
  rules: LocalFirstRule[];
  maxCandidateSkills: number;
  skillFilter?: string[];
}): LocalFirstRule[] {
  const normalizedBody = params.body.toLowerCase();
  const allowedSkills = params.skillFilter ? new Set(params.skillFilter) : null;
  const out: LocalFirstRule[] = [];
  for (const rule of params.rules) {
    if (allowedSkills && !allowedSkills.has(rule.skill)) {
      continue;
    }
    if (rule.match.some((entry) => normalizedBody.includes(entry.toLowerCase()))) {
      out.push(rule);
    }
    if (out.length >= params.maxCandidateSkills) {
      break;
    }
  }
  return out;
}

function resolveModelOnlyRules(params: {
  cfg: OpenClawConfig;
  workspaceDir: string;
  skillFilter?: string[];
}): LocalFirstRule[] {
  const snapshot = buildWorkspaceSkillSnapshot(params.workspaceDir, {
    config: params.cfg,
    skillFilter: params.skillFilter,
  });
  return (snapshot.resolvedSkills ?? [])
    .map((skill): LocalFirstRule | null => {
      const name = skill.name?.trim();
      if (!name) {
        return null;
      }
      return {
        skill: name,
        match: [] as string[],
        description: skill.description?.trim() || undefined,
      };
    })
    .filter((rule): rule is LocalFirstRule => Boolean(rule));
}

function resolveModelRef(params: {
  raw?: string;
  defaultProvider: string;
  aliasIndex: ModelAliasIndex;
}): { provider: string; model: string } | null {
  const raw = params.raw?.trim();
  if (!raw) {
    return null;
  }
  const resolved = resolveModelRefFromString({
    raw,
    defaultProvider: params.defaultProvider,
    aliasIndex: params.aliasIndex,
  });
  return resolved ? { provider: resolved.ref.provider, model: resolved.ref.model } : null;
}

function resolveExecutorModel(params: {
  localFirst: ResolvedLocalFirstConfig;
  defaultProvider: string;
  aliasIndex: ModelAliasIndex;
}): { provider: string; model: string } | null {
  return resolveModelRef({
    raw: params.localFirst.executorModel ?? params.localFirst.model,
    defaultProvider: params.defaultProvider,
    aliasIndex: params.aliasIndex,
  });
}

function resolveRouterModel(params: {
  localFirst: ResolvedLocalFirstConfig;
  defaultProvider: string;
  aliasIndex: ModelAliasIndex;
  fallbackModel: { provider: string; model: string } | null;
  executorModel: { provider: string; model: string } | null;
}): { provider: string; model: string } | null {
  return (
    resolveModelRef({
      raw: params.localFirst.routerModel,
      defaultProvider: params.defaultProvider,
      aliasIndex: params.aliasIndex,
    }) ??
    params.fallbackModel ??
    params.executorModel
  );
}

async function runLocalRouter(params: {
  cfg: OpenClawConfig;
  agentId: string;
  agentDir: string;
  workspaceDir: string;
  provider: string;
  model: string;
  timeoutMs: number;
  prompt: string;
}): Promise<Record<string, unknown> | null> {
  const sessionId = `local-first-router-${crypto.randomUUID()}`;
  const sessionFile = path.join(os.tmpdir(), `${sessionId}.json`);
  log.info(
    `[local-first] router-start agent=${params.agentId} provider=${params.provider} model=${params.model} timeoutMs=${params.timeoutMs}`,
  );
  const result = await runEmbeddedPiAgent({
    sessionId,
    agentId: params.agentId,
    sessionFile,
    workspaceDir: params.workspaceDir,
    agentDir: params.agentDir,
    config: params.cfg,
    skillsSnapshot: EMPTY_SKILLS_SNAPSHOT,
    prompt: params.prompt,
    disableTools: true,
    provider: params.provider,
    model: params.model,
    thinkLevel: "off",
    verboseLevel: "off",
    reasoningLevel: "off",
    bootstrapContextMode: "lightweight",
    timeoutMs: params.timeoutMs,
    runId: sessionId,
    extraSystemPrompt:
      "You are a routing classifier. Return JSON only. Do not answer the user request.",
  });
  const parsed = extractJsonObject(extractText(result.payloads));
  log.info(
    `[local-first] router-result agent=${params.agentId} provider=${params.provider} model=${params.model} parsed=${JSON.stringify(parsed ?? {})}`,
  );
  return parsed;
}

function resolveLocalSkillFilter(params: {
  strategy: "hybrid" | "model_only";
  requestedSkillFilter?: string[];
  candidateRules: LocalFirstRule[];
}): string[] | undefined {
  if (params.strategy === "model_only") {
    return params.requestedSkillFilter;
  }
  if (params.candidateRules.length === 1) {
    return intersectSkillFilters(params.requestedSkillFilter, [params.candidateRules[0].skill]);
  }
  if (params.requestedSkillFilter) {
    return params.requestedSkillFilter;
  }
  return undefined;
}

export async function resolveLocalFirstRoute(
  params: ResolveLocalFirstRouteParams,
): Promise<LocalFirstRouteDecision> {
  const localFirst = resolveLocalFirstConfig(params.cfg, params.agentId);
  if (!localFirst?.enabled) {
    log.debug(`[local-first] route=cloud reason=disabled agent=${params.agentId}`);
    return { kind: "cloud", reason: "disabled" };
  }
  if (params.opts?.isHeartbeat) {
    log.debug(`[local-first] route=cloud reason=heartbeat agent=${params.agentId}`);
    return { kind: "cloud", reason: "heartbeat" };
  }
  if ((params.opts?.images?.length ?? 0) > 0) {
    log.info(`[local-first] route=cloud reason=images_present agent=${params.agentId}`);
    return { kind: "cloud", reason: "images_present" };
  }
  const body = params.body.trim();
  if (!body) {
    log.info(`[local-first] route=cloud reason=empty_body agent=${params.agentId}`);
    return { kind: "cloud", reason: "empty_body" };
  }
  if (body.startsWith("/")) {
    log.info(`[local-first] route=cloud reason=slash_command agent=${params.agentId}`);
    return { kind: "cloud", reason: "slash_command" };
  }
  const maxInputChars = localFirst.maxInputChars ?? DEFAULT_MAX_INPUT_CHARS;
  if (body.length > maxInputChars) {
    log.info(
      `[local-first] route=cloud reason=input_too_long agent=${params.agentId} chars=${body.length} max=${maxInputChars}`,
    );
    return { kind: "cloud", reason: "input_too_long" };
  }

  const requestedSkillFilter = params.opts?.skillFilter;
  const strategy = localFirst.strategy ?? "hybrid";
  const normalizedRules =
    strategy === "model_only"
      ? resolveModelOnlyRules({
          cfg: params.cfg,
          workspaceDir: params.workspaceDir,
          skillFilter: requestedSkillFilter,
        })
      : ((localFirst.rules ?? []) as LocalFirstRule[])
          .map((rule: LocalFirstRule) => normalizeRule(rule))
          .filter((rule: LocalFirstRule | null): rule is LocalFirstRule => Boolean(rule));
  if (normalizedRules.length === 0) {
    const reason = strategy === "model_only" ? "no_available_skills" : "no_rules";
    log.info(`[local-first] route=cloud reason=${reason} agent=${params.agentId}`);
    return { kind: "cloud", reason };
  }
  if (strategy === "model_only") {
    log.info(
      `[local-first] model_only agent=${params.agentId} available_skills=${normalizedRules.map((rule) => rule.skill).join(",") || "(none)"}`,
    );
  }

  const maxCandidateSkills = localFirst.maxCandidateSkills ?? DEFAULT_MAX_CANDIDATE_SKILLS;
  const candidateRules =
    strategy === "model_only"
      ? normalizedRules
      : selectCandidateRules({
          body,
          rules: normalizedRules,
          maxCandidateSkills,
          skillFilter: requestedSkillFilter,
        });
  if (candidateRules.length === 0) {
    const reason = strategy === "model_only" ? "no_available_skills" : "no_rule_match";
    log.info(`[local-first] route=cloud reason=${reason} agent=${params.agentId}`);
    return { kind: "cloud", reason };
  }
  log.info(
    `[local-first] candidates agent=${params.agentId} strategy=${strategy} skills=${candidateRules.map((rule) => rule.skill).join(",")}`,
  );

  const fallbackModelRef = resolveModelRef({
    raw: localFirst.fallbackModel ?? localFirst.cloudModel,
    defaultProvider: params.defaultProvider,
    aliasIndex: params.aliasIndex,
  });
  const executionModelRef = resolveExecutorModel({
    localFirst,
    defaultProvider: params.defaultProvider,
    aliasIndex: params.aliasIndex,
  });
  if (!executionModelRef) {
    log.warn(`[local-first] route=cloud reason=missing_local_model agent=${params.agentId}`);
    return { kind: "cloud", reason: "missing_local_model" };
  }
  const routerModelRef =
    resolveRouterModel({
      localFirst,
      defaultProvider: params.defaultProvider,
      aliasIndex: params.aliasIndex,
      fallbackModel: fallbackModelRef,
      executorModel: executionModelRef,
    }) ?? executionModelRef;

  const timeoutMs = (localFirst.timeoutSeconds ?? DEFAULT_ROUTER_TIMEOUT_SECONDS) * 1000;
  try {
    const routed = await runLocalRouter({
      cfg: params.cfg,
      agentId: params.agentId,
      agentDir: params.agentDir,
      workspaceDir: params.workspaceDir,
      provider: routerModelRef.provider,
      model: routerModelRef.model,
      timeoutMs,
      prompt: buildRouterPrompt({
        body,
        capabilityPrompt: localFirst.capabilityPrompt,
        fullContext: params.opts?.fullContext,
        strategy,
      }),
    });
    const decision =
      typeof routed?.decision === "string" ? routed.decision.trim().toLowerCase() : "";
    if (decision !== "local") {
      log.info(
        `[local-first] route=cloud reason=router_cloud agent=${params.agentId} decision=${decision || "unknown"}`, // timeout or parse fail => unknown
      );
      return { kind: "cloud", reason: "router_cloud" };
    }
    const skillFilter = resolveLocalSkillFilter({
      strategy,
      requestedSkillFilter,
      candidateRules,
    });
    if (Array.isArray(skillFilter) && skillFilter.length === 0) {
      log.info(`[local-first] route=cloud reason=skill_not_allowed agent=${params.agentId}`);
      return { kind: "cloud", reason: "skill_not_allowed" };
    }
    log.info(
      `[local-first] route=local agent=${params.agentId} provider=${executionModelRef.provider} model=${executionModelRef.model}`,
    );
    return {
      kind: "local",
      reason: "router_local",
      skillFilter,
      provider: executionModelRef.provider,
      model: executionModelRef.model,
      routedByModel: true,
    };
  } catch {
    log.warn(`[local-first] route=cloud reason=router_error agent=${params.agentId}`);
    return { kind: "cloud", reason: "router_error" };
  }
}

export function resolveCloudFallbackModel(params: {
  cfg: OpenClawConfig;
  agentId: string;
  defaultProvider: string;
  aliasIndex: ModelAliasIndex;
}): { provider: string; model: string } | null {
  const localFirst = resolveLocalFirstConfig(params.cfg, params.agentId);
  return resolveModelRef({
    raw: localFirst?.fallbackModel ?? localFirst?.cloudModel,
    defaultProvider: params.defaultProvider,
    aliasIndex: params.aliasIndex,
  });
}

export function shouldFallbackToCloudReply(
  reply:
    | { text?: string; mediaUrl?: string; mediaUrls?: string[]; isError?: boolean }
    | Array<{
        text?: string;
        mediaUrl?: string;
        mediaUrls?: string[];
        isError?: boolean;
      }>
    | undefined,
): boolean {
  if (!reply) {
    return true;
  }
  const payloads = Array.isArray(reply) ? reply : [reply];
  if (payloads.length === 0) {
    return true;
  }
  if (payloads.some((payload) => payload.isError)) {
    return true;
  }
  return !payloads.some(
    (payload) =>
      Boolean(payload.text?.trim()) ||
      Boolean(payload.mediaUrl) ||
      Boolean(payload.mediaUrls && payload.mediaUrls.length > 0),
  );
}
