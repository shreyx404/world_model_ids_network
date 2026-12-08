// @vitest-environment jsdom

import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { CircuitFlashBackground } from "../CircuitFlashBackground";
import { LoginForm, validateIdentifier, validatePassword } from "../LoginForm";
import { LoginPage } from "../LoginPage";

function setInputValue(input: HTMLInputElement, value: string) {
  const descriptor = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value");
  descriptor?.set?.call(input, value);
  input.dispatchEvent(new Event("input", { bubbles: true }));
  input.dispatchEvent(new Event("change", { bubbles: true }));
}

describe("Login validation helpers", () => {
  it("validates email addresses and usernames properly", () => {
    expect(validateIdentifier("")).toBe("Email or username is required.");
    expect(validateIdentifier("bad@domain")).toContain("valid email");
    expect(validateIdentifier("operator@facility.org")).toBeNull();
    expect(validateIdentifier("ab")).toContain("at least 3 characters");
    expect(validateIdentifier("ops.node_01")).toBeNull();
  });

  it("validates password presence and minimum length", () => {
    expect(validatePassword("")).toBe("Password is required.");
    expect(validatePassword("12345")).toContain("at least 6 characters");
    expect(validatePassword("demo-pass-123")).toBeNull();
  });
});

describe("LoginForm & LoginPage interactive flows", () => {
  let container: HTMLDivElement;
  let root: Root;

  beforeEach(() => {
    (globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
    window.localStorage.clear();
  });

  afterEach(async () => {
    await act(async () => {
      root.unmount();
    });
    container.remove();
    vi.useRealTimers();
  });

  it("blocks invalid submission, displays field errors, and toggles password visibility", async () => {
    const onSuccess = vi.fn();

    await act(async () => {
      root.render(<LoginForm onSuccess={onSuccess} handshakeDelayMs={10} />);
    });

    const form = container.querySelector("form")!;
    const idInput = container.querySelector<HTMLInputElement>("#login-identifier")!;
    const pwInput = container.querySelector<HTMLInputElement>("#login-password")!;
    const toggleBtn = container.querySelector<HTMLButtonElement>('button[aria-label="Show password"]')!;

    expect(pwInput.type).toBe("password");
    await act(async () => {
      toggleBtn.click();
    });
    expect(pwInput.type).toBe("text");
    expect(toggleBtn.getAttribute("aria-pressed")).toBe("true");

    // Submit empty form
    await act(async () => {
      form.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true }));
    });
    expect(onSuccess).not.toHaveBeenCalled();
    expect(container.textContent).toContain("Email or username is required.");
    expect(container.textContent).toContain("Password is required.");

    // Submit invalid email
    await act(async () => {
      setInputValue(idInput, "invalid@host");
      setInputValue(pwInput, "validpass123");
      form.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true }));
    });
    expect(onSuccess).not.toHaveBeenCalled();
    expect(container.textContent).toContain("Enter a valid email address");
  });

  it("completes frontend credential demo flow, persists Remember Me, and handles Google demo", async () => {
    vi.useFakeTimers();
    const onSuccess = vi.fn();

    await act(async () => {
      root.render(<LoginForm onSuccess={onSuccess} handshakeDelayMs={200} />);
    });

    const form = container.querySelector("form")!;
    const idInput = container.querySelector<HTMLInputElement>("#login-identifier")!;
    const pwInput = container.querySelector<HTMLInputElement>("#login-password")!;
    const rememberBox = container.querySelector<HTMLInputElement>("#login-remember")!;

    await act(async () => {
      setInputValue(idInput, "pilot@aether.org");
      setInputValue(pwInput, "secure-demo-key");
      rememberBox.click();
    });

    await act(async () => {
      form.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true }));
    });
    expect(container.textContent).toContain("Initializing Demo Session");

    await act(async () => {
      vi.advanceTimersByTime(220);
    });

    expect(onSuccess).toHaveBeenCalledWith({
      identifier: "pilot@aether.org",
      method: "credentials-demo",
      remembered: true,
    });
    expect(window.localStorage.getItem("aether_demo_remembered_identifier")).toBe("pilot@aether.org");
    expect(container.textContent).toContain("no live auth backend");

    // Trigger Google demo flow
    const googleBtn = Array.from(container.querySelectorAll("button")).find((btn) =>
      btn.textContent?.includes("Continue with Google"),
    )!;
    await act(async () => {
      googleBtn.click();
      vi.advanceTimersByTime(220);
    });
    expect(onSuccess).toHaveBeenLastCalledWith({
      identifier: "google-demo-operator",
      method: "google-demo",
      remembered: true,
    });
  });

  it("renders inline helper notices and custom LoginPage + CircuitFlashBackground branding cleanly", async () => {
    await act(async () => {
      root.render(
        <LoginPage
          brand={{
            brandName: "CUSTOM // GATE",
            systemDesignation: "RESEARCH NODE ALPHA",
          }}
        />,
      );
    });

    expect(container.textContent).toContain("CUSTOM // GATE");
    expect(container.textContent).toContain("RESEARCH NODE ALPHA");
    expect(container.querySelector('[data-testid="circuit-flash-canvas"]')).not.toBeNull();
    expect(container.querySelector('[data-testid="circuit-flash-cursor-hud"]')).not.toBeNull();

    const forgotBtn = Array.from(container.querySelectorAll("button")).find((btn) =>
      btn.textContent?.includes("Forgot password?"),
    )!;
    await act(async () => {
      forgotBtn.click();
    });
    expect(container.textContent).toContain("Password reset unavailable in demo mode");

    const createBtn = Array.from(container.querySelectorAll("button")).find((btn) =>
      btn.textContent?.includes("Create account"),
    )!;
    await act(async () => {
      createBtn.click();
    });
    expect(container.textContent).toContain("Demo enrollment note");
  });

  it("mounts and unmounts CircuitFlashBackground cleanly with pointer-none stacking", async () => {
    await act(async () => {
      root.render(<CircuitFlashBackground cursorRadius={180} dotSpacing={20} />);
    });

    const wrapper = container.firstElementChild as HTMLElement;
    expect(wrapper.getAttribute("aria-hidden")).toBe("true");
    expect(wrapper.className).toContain("pointer-events-none");
    expect(wrapper.className).toContain("z-0");
  });
});
