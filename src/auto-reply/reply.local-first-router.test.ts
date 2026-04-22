import { beforeEach, describe, expect, it, vi } from "vitest";
import type { ModelAliasIndex } from "../agents/model-selection.js";
import { runEmbeddedPiAgent } from "../agents/pi-embedded.js";
import { buildWorkspaceSkillSnapshot } from "../agents/skills.js";
import type { OpenClawConfig } from "../config/config.js";
import {
  resolveCloudFallbackModel,
  resolveLocalFirstRoute,
  shouldFallbackToCloudReply,
} from "./reply/local-first-router.js";

vi.mock("../agents/pi-embedded.js", () => ({
  runEmbeddedPiAgent: vi.fn(),
}));

vi.mock("../agents/skills.js", async () => {
  const actual = await vi.importActual<typeof import("../agents/skills.js")>("../agents/skills.js");
  return {
    ...actual,
    buildWorkspaceSkillSnapshot: vi.fn(actual.buildWorkspaceSkillSnapshot),
  };
});

const aliasIndex: ModelAliasIndex = {
  byAlias: new Map(),
  byKey: new Map(),
};

function makeCfg(): OpenClawConfig {
  return {
    agents: {
      defaults: {
        localFirst: {
          enabled: true,
          capabilityPrompt:
            "Local executor can handle weather lookup and email workflows via tools.",
          executorModel: "local/local-exec",
          routerModel: "openai/gpt-5.2",
          fallbackModel: "openai/gpt-5.1",
          rules: [
            {
              skill: "weather",
              match: ["天气", "weather", "温度"],
              description: "Current weather lookup.",
            },
            {
              skill: "imap-smtp-email",
              match: ["邮件", "email", "发邮件"],
              description: "Read and send email.",
            },
          ],
        },
      },
    },
  };
}

describe("local-first-router", () => {
  beforeEach(() => {
    vi.mocked(runEmbeddedPiAgent).mockReset();
    vi.mocked(buildWorkspaceSkillSnapshot).mockReset();
  });

  it("routes to local when the local router selects a matched skill", async () => {
    vi.mocked(runEmbeddedPiAgent).mockResolvedValueOnce({
      payloads: [{ text: '{"decision":"local","confidence":0.92}' }],
      meta: { durationMs: 1 },
    });

    const result = await resolveLocalFirstRoute({
      cfg: makeCfg(),
      agentId: "main",
      agentDir: "/tmp/agent",
      workspaceDir: "/tmp/workspace",
      defaultProvider: "anthropic",
      aliasIndex,
      body: "查询南京天气",
    });

    expect(result).toEqual({
      kind: "local",
      reason: "router_local",
      skillFilter: ["weather"],
      provider: "local",
      model: "local-exec",
      routedByModel: true,
    });
    expect(runEmbeddedPiAgent).toHaveBeenCalledOnce();
    expect(vi.mocked(runEmbeddedPiAgent).mock.calls[0]?.[0]?.disableTools).toBe(true);
    expect(vi.mocked(runEmbeddedPiAgent).mock.calls[0]?.[0]?.provider).toBe("openai");
    expect(vi.mocked(runEmbeddedPiAgent).mock.calls[0]?.[0]?.model).toBe("gpt-5.2");
  });

  it("falls back to cloud when the router errors", async () => {
    vi.mocked(runEmbeddedPiAgent).mockRejectedValueOnce(new Error("router failed"));

    const result = await resolveLocalFirstRoute({
      cfg: makeCfg(),
      agentId: "main",
      agentDir: "/tmp/agent",
      workspaceDir: "/tmp/workspace",
      defaultProvider: "anthropic",
      aliasIndex,
      body: "查一下天气",
    });

    expect(result).toEqual({
      kind: "cloud",
      reason: "router_error",
    });
  });

  it("skips local-first when no rule matches", async () => {
    const result = await resolveLocalFirstRoute({
      cfg: makeCfg(),
      agentId: "main",
      agentDir: "/tmp/agent",
      workspaceDir: "/tmp/workspace",
      defaultProvider: "anthropic",
      aliasIndex,
      body: "帮我写一份创业计划书",
    });

    expect(result).toEqual({
      kind: "cloud",
      reason: "no_rule_match",
    });
    expect(runEmbeddedPiAgent).not.toHaveBeenCalled();
  });

  it("supports model_only strategy without keyword hard-gate matches", async () => {
    vi.mocked(buildWorkspaceSkillSnapshot).mockReturnValue({
      prompt: "",
      skills: [{ name: "weather" }, { name: "imap-smtp-email" }],
      resolvedSkills: [
        { name: "weather", description: "Current weather lookup." },
        { name: "imap-smtp-email", description: "Read and send email." },
      ] as never,
    });
    vi.mocked(runEmbeddedPiAgent).mockResolvedValueOnce({
      payloads: [{ text: '{"decision":"local","confidence":0.77}' }],
      meta: { durationMs: 1 },
    });

    const cfg: OpenClawConfig = {
      agents: {
        defaults: {
          localFirst: {
            enabled: true,
            strategy: "model_only",
            capabilityPrompt:
              "Local executor can handle weather lookup and email workflows via tools.",
            routerModel: "openai/gpt-5.2",
            executorModel: "local/local-exec",
          },
        },
      },
    };

    const result = await resolveLocalFirstRoute({
      cfg,
      agentId: "main",
      agentDir: "/tmp/agent",
      workspaceDir: "/tmp/workspace",
      defaultProvider: "anthropic",
      aliasIndex,
      body: "今天南京热不热",
    });

    expect(result).toEqual({
      kind: "local",
      reason: "router_local",
      skillFilter: undefined,
      provider: "local",
      model: "local-exec",
      routedByModel: true,
    });
    const prompt = String(vi.mocked(runEmbeddedPiAgent).mock.calls[0]?.[0]?.prompt ?? "");
    expect(prompt.startsWith("今天南京热不热")).toBe(true);
    expect(prompt).toContain("Routing task:");
    expect(prompt).toContain("Configured local capabilities:");
    expect(prompt).toContain("weather lookup and email workflows");
    expect(prompt).not.toContain("Candidate local skills:");
  });

  it("includes main agent context in the router prompt when provided", async () => {
    vi.mocked(buildWorkspaceSkillSnapshot).mockReturnValue({
      prompt: "",
      skills: [{ name: "weather" }],
      resolvedSkills: [{ name: "weather", description: "Current weather lookup." }] as never,
    });
    vi.mocked(runEmbeddedPiAgent).mockResolvedValueOnce({
      payloads: [{ text: '{"decision":"cloud","confidence":0.6}' }],
      meta: { durationMs: 1 },
    });

    await resolveLocalFirstRoute({
      cfg: {
        agents: {
          defaults: {
            localFirst: {
              enabled: true,
              strategy: "model_only",
              capabilityPrompt: "Local executor can handle weather lookup.",
              routerModel: "openai/gpt-5.2",
              executorModel: "local/local-exec",
            },
          },
        },
      },
      agentId: "main",
      agentDir: "/tmp/agent",
      workspaceDir: "/tmp/workspace",
      defaultProvider: "anthropic",
      aliasIndex,
      body: "那明天呢",
      opts: {
        fullContext: "[Thread history - for context]\n用户刚刚问过南京今天的天气\n\n那明天呢",
      },
    });

    const prompt = String(vi.mocked(runEmbeddedPiAgent).mock.calls[0]?.[0]?.prompt ?? "");
    expect(prompt.startsWith("[Thread history - for context]")).toBe(true);
    expect(prompt).toContain("Routing task:");
    expect(prompt).toContain("用户刚刚问过南京今天的天气");
    expect(prompt).toContain("那明天呢");
  });

  it("resolves explicit cloud fallback models", () => {
    expect(
      resolveCloudFallbackModel({
        cfg: makeCfg(),
        agentId: "main",
        defaultProvider: "anthropic",
        aliasIndex,
      }),
    ).toEqual({
      provider: "openai",
      model: "gpt-5.1",
    });
  });

  it("keeps backward-compatible localFirst aliases working", async () => {
    vi.mocked(runEmbeddedPiAgent).mockResolvedValueOnce({
      payloads: [{ text: '{"decision":"local","confidence":0.92}' }],
      meta: { durationMs: 1 },
    });

    const cfg: OpenClawConfig = {
      agents: {
        defaults: {
          localFirst: {
            enabled: true,
            model: "local/legacy-exec",
            cloudModel: "openai/gpt-5.2",
            rules: [{ skill: "weather", match: ["天气"] }],
          },
        },
      },
    };

    const result = await resolveLocalFirstRoute({
      cfg,
      agentId: "main",
      agentDir: "/tmp/agent",
      workspaceDir: "/tmp/workspace",
      defaultProvider: "anthropic",
      aliasIndex,
      body: "今天天气",
    });

    expect(result).toEqual({
      kind: "local",
      reason: "router_local",
      skillFilter: ["weather"],
      provider: "local",
      model: "legacy-exec",
      routedByModel: true,
    });
    expect(vi.mocked(runEmbeddedPiAgent).mock.calls[0]?.[0]?.provider).toBe("openai");
    expect(vi.mocked(runEmbeddedPiAgent).mock.calls[0]?.[0]?.model).toBe("gpt-5.2");
  });

  it("treats empty and error replies as cloud-fallback candidates", () => {
    expect(shouldFallbackToCloudReply(undefined)).toBe(true);
    expect(shouldFallbackToCloudReply({ text: "", isError: false })).toBe(true);
    expect(shouldFallbackToCloudReply({ text: "failed", isError: true })).toBe(true);
    expect(shouldFallbackToCloudReply({ text: "ok", isError: false })).toBe(false);
  });
});
