// @vitest-environment jsdom
import { StrictMode } from "react";
import { cleanup, render } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import { useWebMCPTool, type AskAgent } from "./use-webmcp-tool";

type Tool = { name: string };

/**
 * Chrome's `document.modelContext`: a taken name throws, and a tool is removed only by
 * aborting the signal it was registered with. Chrome has no `unregisterTool`.
 */
function chromeModelContext() {
  const tools = new Map<string, Tool>();
  return {
    tools,
    registerTool(tool: Tool, options?: { signal?: AbortSignal }) {
      if (tools.has(tool.name)) throw new Error(`Duplicate tool name: ${tool.name}`);
      tools.set(tool.name, tool);
      options?.signal?.addEventListener("abort", () => tools.delete(tool.name), { once: true });
    },
  };
}

function installModelContext(modelContext: object) {
  Object.defineProperty(document, "modelContext", { configurable: true, value: modelContext });
}

function Widget({ enabled = true, agentName = "Support" }: { enabled?: boolean; agentName?: string }) {
  const ask = { current: null as AskAgent | null };
  useWebMCPTool({ enabled, agentName, ask });
  return null;
}

afterEach(() => {
  cleanup();
  Object.defineProperty(document, "modelContext", { configurable: true, value: undefined });
});

describe("useWebMCPTool in Chrome", () => {
  it("removes ask_agent when the widget unmounts", () => {
    const modelContext = chromeModelContext();
    installModelContext(modelContext);
    const { unmount } = render(<Widget />);
    expect([...modelContext.tools.keys()]).toEqual(["ask_agent"]);

    unmount();

    expect(modelContext.tools.size).toBe(0);
  });

  it("keeps a single ask_agent through StrictMode's mount, unmount and remount", () => {
    const modelContext = chromeModelContext();
    installModelContext(modelContext);

    render(
      <StrictMode>
        <Widget />
      </StrictMode>,
    );

    expect([...modelContext.tools.keys()]).toEqual(["ask_agent"]);
  });

  it("re-registers under the same name when the agent's name arrives", () => {
    const modelContext = chromeModelContext();
    installModelContext(modelContext);
    const { rerender } = render(<Widget agentName="Support" />);

    rerender(<Widget agentName="Billing" />);

    expect([...modelContext.tools.keys()]).toEqual(["ask_agent"]);
  });

  it("removes ask_agent when the widget is turned off", () => {
    const modelContext = chromeModelContext();
    installModelContext(modelContext);
    const { rerender } = render(<Widget enabled />);

    rerender(<Widget enabled={false} />);

    expect(modelContext.tools.size).toBe(0);
  });
});
