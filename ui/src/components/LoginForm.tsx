import { type FormEvent, useEffect, useState } from "react";

export type LoginMethod = "credentials-demo" | "google-demo";

export interface LoginSuccessPayload {
  identifier: string;
  method: LoginMethod;
  remembered: boolean;
}

export interface LoginFormProps {
  /** Called after frontend demonstration validation completes. */
  onSuccess?: (payload: LoginSuccessPayload) => void;
  /** Simulated handshake latency in ms (useful for smooth feedback or tests). */
  handshakeDelayMs?: number;
}

const REMEMBER_STORAGE_KEY = "aether_demo_remembered_identifier";

const EMAIL_PATTERN = /^[^\s@]+@[^\s@]+\.[^\s@]{2,}$/;
const USERNAME_PATTERN = /^[a-zA-Z0-9._-]{3,64}$/;

export function validateIdentifier(raw: string): string | null {
  const value = raw.trim();
  if (!value) {
    return "Email or username is required.";
  }
  if (value.includes("@")) {
    if (!EMAIL_PATTERN.test(value)) {
      return "Enter a valid email address (e.g. operator@domain.org).";
    }
    return null;
  }
  if (!USERNAME_PATTERN.test(value)) {
    return "Username must be at least 3 characters (letters, numbers, ., _, -).";
  }
  return null;
}

export function validatePassword(value: string): string | null {
  if (!value) {
    return "Password is required.";
  }
  if (value.length < 6) {
    return "Password must be at least 6 characters for demo validation.";
  }
  return null;
}

function EyeIcon({ open }: { open: boolean }) {
  if (open) {
    return (
      <svg className="h-4 w-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" aria-hidden="true">
        <path d="M2 12s3.5-6.5 10-6.5S22 12 22 12s-3.5 6.5-10 6.5S2 12 2 12Z" />
        <circle cx="12" cy="12" r="3" />
      </svg>
    );
  }
  return (
    <svg className="h-4 w-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" aria-hidden="true">
      <path d="M3 3l18 18" />
      <path d="M10.6 5.7A10.7 10.7 0 0 1 12 5.5c6.5 0 10 6.5 10 6.5a17.6 17.6 0 0 1-3.3 4.3" />
      <path d="M6.6 6.7C4 8.5 2 12 2 12s3.5 6.5 10 6.5c1.6 0 3-.4 4.2-1" />
      <path d="M9.9 9.9a3 3 0 0 0 4.2 4.2" />
    </svg>
  );
}

function GoogleMark() {
  return (
    <svg className="h-4 w-4 shrink-0" viewBox="0 0 24 24" aria-hidden="true">
      <path
        fill="#CBD5E1"
        d="M21.8 12.2c0-.7-.1-1.4-.2-2H12v3.8h5.5a4.7 4.7 0 0 1-2 3.1v2.6h3.3c1.9-1.8 3-4.4 3-7.5Z"
      />
      <path
        fill="#94A3B8"
        d="M12 22c2.7 0 5-.9 6.7-2.4l-3.3-2.6c-.9.6-2.1 1-3.4 1-2.6 0-4.9-1.8-5.7-4.2H2.9v2.7A10 10 0 0 0 12 22Z"
      />
      <path
        fill="#7AD2E8"
        d="M6.3 13.8a6 6 0 0 1 0-3.7V7.4H2.9a10 10 0 0 0 0 9.1l3.4-2.7Z"
      />
      <path
        fill="#E2E8F0"
        d="M12 6c1.5 0 2.8.5 3.8 1.5l2.8-2.8A10 10 0 0 0 2.9 7.4l3.4 2.7C7.1 7.8 9.4 6 12 6Z"
      />
    </svg>
  );
}

export function LoginForm({ onSuccess, handshakeDelayMs = 500 }: LoginFormProps) {
  const [identifier, setIdentifier] = useState("");
  const [password, setPassword] = useState("");
  const [rememberMe, setRememberMe] = useState(false);
  const [showPassword, setShowPassword] = useState(false);

  const [identifierError, setIdentifierError] = useState<string | null>(null);
  const [passwordError, setPasswordError] = useState<string | null>(null);
  const [formError, setFormError] = useState<string | null>(null);

  const [busyMode, setBusyMode] = useState<LoginMethod | null>(null);
  const [successMessage, setSuccessMessage] = useState<string | null>(null);
  const [helperNotice, setHelperNotice] = useState<"forgot" | "create" | null>(null);

  useEffect(() => {
    try {
      const saved = window.localStorage.getItem(REMEMBER_STORAGE_KEY);
      if (saved) {
        setIdentifier(saved);
        setRememberMe(true);
      }
    } catch {
      // Ignore storage access errors in restricted environments.
    }
  }, []);

  const isBusy = busyMode !== null;

  const completeDemoAuth = (method: LoginMethod, activeIdentifier: string, remembered: boolean) => {
    if (remembered && method === "credentials-demo") {
      try {
        window.localStorage.setItem(REMEMBER_STORAGE_KEY, activeIdentifier);
      } catch {
        // Ignore storage write errors.
      }
    } else if (!remembered) {
      try {
        window.localStorage.removeItem(REMEMBER_STORAGE_KEY);
      } catch {
        // Ignore storage removal errors.
      }
    }

    setBusyMode(null);
    setSuccessMessage(
      method === "google-demo"
        ? "Simulated Google OAuth demo session initialized (frontend demo only — no live Google auth backend)."
        : `Demo session initialized for "${activeIdentifier}" (frontend validation only — no live auth backend).`,
    );

    onSuccess?.({
      identifier: activeIdentifier,
      method,
      remembered,
    });
  };

  const handleSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (isBusy) return;

    const idErr = validateIdentifier(identifier);
    const pwErr = validatePassword(password);

    setIdentifierError(idErr);
    setPasswordError(pwErr);
    setSuccessMessage(null);

    if (idErr || pwErr) {
      setFormError("Review highlighted fields before continuing.");
      return;
    }

    setFormError(null);
    setHelperNotice(null);
    setBusyMode("credentials-demo");

    const trimmedId = identifier.trim();
    window.setTimeout(() => {
      completeDemoAuth("credentials-demo", trimmedId, rememberMe);
    }, handshakeDelayMs);
  };

  const handleGoogleDemo = () => {
    if (isBusy) return;
    setIdentifierError(null);
    setPasswordError(null);
    setFormError(null);
    setSuccessMessage(null);
    setHelperNotice(null);
    setBusyMode("google-demo");

    window.setTimeout(() => {
      completeDemoAuth("google-demo", "google-demo-operator", rememberMe);
    }, handshakeDelayMs);
  };

  return (
    <div className="w-full">
      {/* Terminal header */}
      <div className="mb-6">
        <div className="flex items-center justify-between gap-2">
          <span className="font-mono-tabular text-[10px] tracking-[0.2em] text-[#67D5EB]/85 uppercase">
            AUTH // NODE HANDSHAKE
          </span>
          <span className="font-mono-tabular border border-[#223548] bg-[#0B131D] px-2 py-0.5 text-[9px] tracking-[0.16em] text-[#9BB7C9] uppercase">
            DEMO MODE
          </span>
        </div>

        <h1 className="font-display mt-3 text-3xl font-light tracking-tight text-[#EDF4FA] sm:text-[2.15rem]">
          Welcome back
        </h1>
        <p className="mt-1.5 text-sm leading-relaxed text-[#8CA0B3]">
          Authenticate your operator session to enter the telemetry and detection workspace.
        </p>
      </div>

      {/* Explicit frontend demonstration notice */}
      <div
        role="note"
        className="mb-5 border-l-2 border-[#67D5EB]/60 bg-[#0B121B]/80 px-3 py-2 text-xs leading-relaxed text-[#9EB3C6]"
      >
        <span className="font-mono-tabular text-[10px] tracking-[0.14em] text-[#67D5EB] uppercase">
          Frontend Demo Notice ·{" "}
        </span>
        No authentication server is attached. Inputs are validated locally to preview the secure terminal flow.
      </div>

      {formError && (
        <div
          role="alert"
          className="mb-4 border border-[#9E4747]/70 bg-[#241013]/75 px-3 py-2.5 text-xs text-[#F2C6C6]"
        >
          {formError}
        </div>
      )}

      {successMessage && (
        <div
          role="status"
          className="mb-4 border border-[#458E9A]/70 bg-[#0D2129]/80 px-3 py-2.5 text-xs text-[#C7F0F8]"
        >
          {successMessage}
        </div>
      )}

      <form onSubmit={handleSubmit} noValidate className="space-y-4">
        {/* Email or username */}
        <div>
          <label
            htmlFor="login-identifier"
            className="font-mono-tabular mb-1.5 block text-[11px] tracking-[0.14em] text-[#A9BCCF] uppercase"
          >
            Email or username
          </label>
          <input
            id="login-identifier"
            name="identifier"
            type="text"
            autoComplete="username"
            required
            disabled={isBusy}
            value={identifier}
            onChange={(e) => {
              setIdentifier(e.target.value);
              if (identifierError) setIdentifierError(validateIdentifier(e.target.value));
              if (formError) setFormError(null);
            }}
            onBlur={() => {
              if (identifier.trim().length > 0) {
                setIdentifierError(validateIdentifier(identifier));
              }
            }}
            placeholder="operator@facility.org"
            aria-invalid={identifierError !== null}
            aria-describedby={identifierError ? "login-identifier-error" : undefined}
            className={`w-full rounded-xs border bg-[#060A10]/90 px-3.5 py-2.5 text-sm text-[#EDF4FA] placeholder-[#4B5F73] transition-colors outline-none disabled:opacity-60 ${
              identifierError
                ? "border-[#B55353] focus:border-[#D97272] focus:ring-1 focus:ring-[#D97272]/40"
                : "border-[#1D2B3A] focus:border-[#67D5EB] focus:ring-1 focus:ring-[#67D5EB]/30"
            }`}
          />
          {identifierError && (
            <p id="login-identifier-error" className="mt-1.5 text-xs text-[#EB9494]">
              {identifierError}
            </p>
          )}
        </div>

        {/* Password + toggle */}
        <div>
          <label
            htmlFor="login-password"
            className="font-mono-tabular mb-1.5 block text-[11px] tracking-[0.14em] text-[#A9BCCF] uppercase"
          >
            Password
          </label>
          <div className="relative">
            <input
              id="login-password"
              name="password"
              type={showPassword ? "text" : "password"}
              autoComplete="current-password"
              required
              disabled={isBusy}
              value={password}
              onChange={(e) => {
                setPassword(e.target.value);
                if (passwordError) setPasswordError(validatePassword(e.target.value));
                if (formError) setFormError(null);
              }}
              placeholder="Minimum 6 characters"
              aria-invalid={passwordError !== null}
              aria-describedby={passwordError ? "login-password-error" : undefined}
              className={`w-full rounded-xs border bg-[#060A10]/90 py-2.5 pr-11 pl-3.5 text-sm text-[#EDF4FA] placeholder-[#4B5F73] transition-colors outline-none disabled:opacity-60 ${
                passwordError
                  ? "border-[#B55353] focus:border-[#D97272] focus:ring-1 focus:ring-[#D97272]/40"
                  : "border-[#1D2B3A] focus:border-[#67D5EB] focus:ring-1 focus:ring-[#67D5EB]/30"
              }`}
            />
            <button
              type="button"
              onClick={() => setShowPassword((prev) => !prev)}
              aria-label={showPassword ? "Hide password" : "Show password"}
              aria-pressed={showPassword}
              disabled={isBusy}
              className="absolute inset-y-0 right-0 flex cursor-pointer items-center px-3 text-[#7D93A8] transition-colors hover:text-[#B9E8F6] focus:text-[#67D5EB] focus:outline-none disabled:cursor-not-allowed"
            >
              <EyeIcon open={showPassword} />
            </button>
          </div>
          {passwordError && (
            <p id="login-password-error" className="mt-1.5 text-xs text-[#EB9494]">
              {passwordError}
            </p>
          )}
        </div>

        {/* Remember me + Forgot password */}
        <div className="flex flex-wrap items-center justify-between gap-2 pt-0.5">
          <label
            htmlFor="login-remember"
            className="inline-flex cursor-pointer items-center gap-2 text-xs text-[#9BB0C3] select-none"
          >
            <input
              id="login-remember"
              type="checkbox"
              checked={rememberMe}
              disabled={isBusy}
              onChange={(e) => setRememberMe(e.target.checked)}
              className="h-3.5 w-3.5 cursor-pointer rounded-xs border border-[#2A3D52] bg-[#060A10] accent-[#67D5EB]"
            />
            <span>Remember me</span>
          </label>

          <button
            type="button"
            onClick={() => setHelperNotice((cur) => (cur === "forgot" ? null : "forgot"))}
            className="cursor-pointer text-xs text-[#79CBE0] transition-colors hover:text-[#B8EFFB] focus:underline focus:outline-none"
          >
            Forgot password?
          </button>
        </div>

        {/* Primary Sign In */}
        <button
          type="submit"
          disabled={isBusy}
          className="font-mono-tabular group relative flex w-full cursor-pointer items-center justify-center gap-2.5 rounded-xs border border-[#4EACC2]/70 bg-[#0E2430]/85 px-4 py-2.5 text-xs tracking-[0.16em] text-[#E6F8FC] uppercase transition-all duration-200 hover:border-[#7BE0F5] hover:bg-[#133242] hover:shadow-[0_0_24px_rgba(103,213,235,0.16)] focus:ring-2 focus:ring-[#67D5EB]/45 focus:outline-none disabled:cursor-wait disabled:opacity-65"
        >
          {busyMode === "credentials-demo" ? (
            <>
              <span className="h-2 w-2 rounded-full bg-[#67D5EB] motion-safe:animate-ping" aria-hidden="true" />
              <span>Initializing Demo Session…</span>
            </>
          ) : (
            <span>Sign In</span>
          )}
        </button>

        {/* Secondary divider */}
        <div className="flex items-center gap-3 py-1" aria-hidden="true">
          <div className="h-px flex-1 bg-[#1B2734]" />
          <span className="font-mono-tabular text-[10px] tracking-[0.18em] text-[#5F748A] uppercase">
            Or Federated Demo
          </span>
          <div className="h-px flex-1 bg-[#1B2734]" />
        </div>

        {/* Secondary Google Sign-In */}
        <button
          type="button"
          onClick={handleGoogleDemo}
          disabled={isBusy}
          className="flex w-full cursor-pointer items-center justify-center gap-2.5 rounded-xs border border-[#243242] bg-[#080D14]/80 px-4 py-2.5 text-xs font-medium text-[#CBD8E4] transition-colors duration-200 hover:border-[#3A5168] hover:bg-[#0D1622] hover:text-[#EDF4FA] focus:ring-2 focus:ring-[#67D5EB]/30 focus:outline-none disabled:cursor-wait disabled:opacity-65"
        >
          <GoogleMark />
          <span>
            {busyMode === "google-demo"
              ? "Simulating Google Sign-In…"
              : "Continue with Google (Demo)"}
          </span>
        </button>
      </form>

      {/* Inline contextual notices for Forgot Password / Create Account */}
      {helperNotice && (
        <div
          role="region"
          aria-live="polite"
          className="mt-4 border border-[#213344] bg-[#070C13]/90 px-3 py-2.5 text-xs leading-relaxed text-[#9CB3C7]"
        >
          {helperNotice === "forgot" ? (
            <p>
              <strong className="font-medium text-[#D5E9F5]">Password reset unavailable in demo mode:</strong>{" "}
              no backend identity store is connected. Enter any valid email/username and a password of 6+ characters to preview the signed-in workspace.
            </p>
          ) : (
            <p>
              <strong className="font-medium text-[#D5E9F5]">Demo enrollment note:</strong>{" "}
              account creation is disabled because this build uses a frontend demonstration flow. Use any valid identifier and 6+ character password above to enter the workspace.
            </p>
          )}
        </div>
      )}

      {/* Footer create account row */}
      <div className="mt-5 flex items-center justify-between border-t border-[#18232E] pt-4 text-xs text-[#768B9E]">
        <span>New operator terminal?</span>
        <button
          type="button"
          onClick={() => setHelperNotice((cur) => (cur === "create" ? null : "create"))}
          className="font-mono-tabular cursor-pointer text-[11px] tracking-[0.12em] text-[#7FD3E8] uppercase transition-colors hover:text-[#C5F3FD] focus:underline focus:outline-none"
        >
          Create account
        </button>
      </div>
    </div>
  );
}
