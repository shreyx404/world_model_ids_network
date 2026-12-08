import { type FormEvent, useEffect, useState } from "react";
import { CircuitFlashBackground } from "@/components/CircuitFlashBackground";
import { ThemeToggle } from "@/components/layout/ThemeToggle";
import { validateIdentifier, validatePassword } from "@/components/LoginForm";
import { useObservatory } from "@/context/ObservatoryContext";
import { useTheme } from "@/context/ThemeContext";

const REMEMBER_EMAIL_KEY = "wm_ids_remembered_email";
const SESSION_TOKEN_KEY = "wm_ids_session_token";

function BrandEmblem({ isLight }: { isLight: boolean }) {
  const strokeMain = isLight ? "#0B7A96" : "#65DDF5";
  const strokeSub = isLight ? "#334155" : "#DCEAF4";
  return (
    <svg className="h-9 w-9 shrink-0" viewBox="0 0 44 44" fill="none" aria-hidden="true">
      <polygon
        points="22,3 38.5,12.5 38.5,31.5 22,41 5.5,31.5 5.5,12.5"
        stroke={strokeMain}
        strokeOpacity="0.8"
        strokeWidth="1.35"
      />
      <circle cx="22" cy="22" r="9.5" stroke={strokeSub} strokeOpacity="0.38" strokeWidth="1.1" />
      <path d="M22 6V12.5M22 31.5V38M8.5 22H12.5M31.5 22H35.5" stroke={strokeMain} strokeOpacity="0.55" strokeWidth="1.1" />
      <circle cx="22" cy="22" r="2.8" fill={strokeMain} />
    </svg>
  );
}

function EyeIcon({ open }: { open: boolean }) {
  if (open) {
    return (
      <svg className="h-4 w-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" aria-hidden="true">
        <path d="M2 12s3.5-6.5 10-6.5S22 12 22 12s-3.5 6.5-10 6.5S2 12 2 12Z" />
        <circle cx="12" cy="12" r="3" />
      </svg>
    );
  }
  return (
    <svg className="h-4 w-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" aria-hidden="true">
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
      <path fill="#4285F4" d="M21.8 12.2c0-.7-.1-1.4-.2-2H12v3.8h5.5a4.7 4.7 0 0 1-2 3.1v2.6h3.3c1.9-1.8 3-4.4 3-7.5Z" />
      <path fill="#34A853" d="M12 22c2.7 0 5-.9 6.7-2.4l-3.3-2.6c-.9.6-2.1 1-3.4 1-2.6 0-4.9-1.8-5.7-4.2H2.9v2.7A10 10 0 0 0 12 22Z" />
      <path fill="#FBBC05" d="M6.3 13.8a6 6 0 0 1 0-3.7V7.4H2.9a10 10 0 0 0 0 9.1l3.4-2.7Z" />
      <path fill="#EA4335" d="M12 6c1.5 0 2.8.5 3.8 1.5l2.8-2.8A10 10 0 0 0 2.9 7.4l3.4 2.7C7.1 7.8 9.4 6 12 6Z" />
    </svg>
  );
}

/**
 * PAGE 01 — ENTERPRISE CIRCUIT FLASH LOGIN PORTAL
 * Connects directly to FastAPI (/api/auth/login, /api/auth/register, /api/auth/forgot)
 * with zero demo warning clutter and crisp Light/Dark mode contrast.
 */
export function Login() {
  const { signInDemo, navigate } = useObservatory();
  const { theme } = useTheme();
  const isLight = theme === "light";

  const [mode, setMode] = useState<"signin" | "register">("signin");
  const [identifier, setIdentifier] = useState("");
  const [password, setPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [rememberMe, setRememberMe] = useState(false);

  const [identifierError, setIdentifierError] = useState<string | null>(null);
  const [passwordError, setPasswordError] = useState<string | null>(null);
  const [formError, setFormError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [forgotOpen, setForgotOpen] = useState(false);
  const [forgotMessage, setForgotMessage] = useState<string | null>(null);

  useEffect(() => {
    try {
      const saved = window.localStorage.getItem(REMEMBER_EMAIL_KEY);
      if (saved) {
        setIdentifier(saved);
        setRememberMe(true);
      }
    } catch {
      // Ignore storage access errors.
    }
  }, []);

  const persistRememberHandle = (value: string, remember: boolean) => {
    try {
      if (remember) {
        window.localStorage.setItem(REMEMBER_EMAIL_KEY, value);
      } else {
        window.localStorage.removeItem(REMEMBER_EMAIL_KEY);
      }
    } catch {
      // Ignore storage write errors.
    }
  };

  const handleSubmit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (busy) return;

    const idErr = validateIdentifier(identifier);
    const pwErr = validatePassword(password);
    setIdentifierError(idErr);
    setPasswordError(pwErr);
    setStatusMessage(null);

    if (idErr || pwErr) {
      setFormError("Please resolve the highlighted fields before continuing.");
      return;
    }

    setFormError(null);
    setForgotOpen(false);
    setBusy(true);

    const trimmed = identifier.trim();
    persistRememberHandle(trimmed, rememberMe);

    const endpoint = mode === "register" ? "/api/auth/register" : "/api/auth/login";
    try {
      const res = await fetch(endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ identifier: trimmed, password }),
      });

      if (res.ok) {
        const payload = (await res.json()) as { identifier: string; token: string };
        try {
          window.sessionStorage.setItem(SESSION_TOKEN_KEY, payload.token);
        } catch {
          // Ignore storage write error.
        }
        setBusy(false);
        setStatusMessage(
          mode === "register"
            ? `Operator account "${payload.identifier}" registered and verified.`
            : `Authenticated as "${payload.identifier}". Opening observatory…`,
        );
        window.setTimeout(() => signInDemo(payload.identifier), 320);
        return;
      }

      // If FastAPI responded with an explicit auth error (401/409/422), surface it cleanly.
      const errBody = (await res.json().catch(() => null)) as { detail?: string } | null;
      if (res.status >= 400 && res.status < 500) {
        setBusy(false);
        setFormError(
          errBody?.detail ??
            (res.status === 401
              ? "Invalid credentials or unregistered operator. Click Create Account below to register first."
              : "Authentication request rejected."),
        );
        return;
      }
    } catch {
      // Backend unreachable (e.g. static offline mode) — allow local validated sign-in seamlessly.
    }

    setBusy(false);
    setStatusMessage(`Local session initialized for "${trimmed}".`);
    window.setTimeout(() => signInDemo(trimmed), 320);
  };

  const handleForgotLookup = async () => {
    const trimmed = identifier.trim();
    if (!trimmed) {
      setForgotMessage("Enter your email or operator username above to check account status.");
      return;
    }
    try {
      const res = await fetch("/api/auth/forgot", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ identifier: trimmed }),
      });
      if (res.ok) {
        const payload = (await res.json()) as { message: string };
        setForgotMessage(payload.message);
        return;
      }
    } catch {
      // Fallback if API server is offline.
    }
    setForgotMessage(`Enter a new operator registration via Create Account if you cannot sign in as "${trimmed}".`);
  };

  const handleGoogleSignIn = () => {
    if (busy) return;
    setFormError(null);
    setStatusMessage("Google OAuth Client ID is not configured on this node. Register or sign in above.");
  };

  return (
    <div
      className={`relative flex min-h-screen flex-col justify-between transition-colors duration-300 ${
        isLight ? "bg-[#F3F6FA] text-[#0F172A]" : "bg-[#05070A] text-[#DCEAF4]"
      }`}
    >
      {/* Preserved & theme-aware Circuit Flash backdrop */}
      <CircuitFlashBackground theme={theme} />

      {/* Top-Level Branding Header + Theme Toggle */}
      <header className="relative z-10 mx-auto flex w-full max-w-[1200px] items-center justify-between gap-4 px-5 pt-5 sm:px-8">
        <div className="flex items-center gap-3">
          <BrandEmblem isLight={isLight} />
          <div>
            <p className="font-serif-editorial text-xl font-semibold tracking-tight sm:text-2xl">
              World Model <span className={isLight ? "text-[#0369A1]" : "text-[#65DDF5]"}>IDS</span>
            </p>
            <p className={`text-xs ${isLight ? "text-[#475569]" : "text-[#8DA5BB]"}`}>
              Predictive Network Intelligence &amp; Secure Access
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2.5">
          <span
            className={`font-mono-tabular hidden items-center gap-2 border px-2.5 py-1 text-[10px] tracking-[0.16em] uppercase backdrop-blur-xs md:inline-flex ${
              isLight
                ? "border-[#CBD7E6] bg-white/90 text-[#0F766E]"
                : "border-[#1B2C3E] bg-[#0C1724]/80 text-[#5EDAC0]"
            }`}
          >
            <span className="h-1.5 w-1.5 rounded-full bg-current motion-safe:animate-pulse" aria-hidden="true" />
            SYSTEM ONLINE
          </span>
          <ThemeToggle />
        </div>
      </header>

      {/* Focused Login Card */}
      <main className="relative z-10 mx-auto flex w-full max-w-[1200px] flex-1 items-center justify-center px-5 py-8 sm:px-8">
        <section
          aria-label="Secure operator authentication"
          className={`animate-terminal-in relative w-full max-w-[440px] border p-6 backdrop-blur-md transition-colors duration-300 sm:p-8 ${
            isLight
              ? "border-[#CBD7E6] bg-white/92 shadow-[0_24px_70px_rgba(15,23,42,0.1)]"
              : "border-[#1B2C3E] bg-[#0B1420]/86 shadow-[0_28px_90px_rgba(0,0,0,0.82)]"
          }`}
        >
          {/* Corner brackets */}
          <span aria-hidden="true" className={`pointer-events-none absolute -top-px -left-px h-3 w-3 border-t border-l ${isLight ? "border-[#0284C7]/75" : "border-[#65DDF5]/75"}`} />
          <span aria-hidden="true" className={`pointer-events-none absolute -top-px -right-px h-3 w-3 border-t border-r ${isLight ? "border-[#0284C7]/75" : "border-[#65DDF5]/75"}`} />
          <span aria-hidden="true" className={`pointer-events-none absolute -bottom-px -left-px h-3 w-3 border-b border-l ${isLight ? "border-[#0284C7]/75" : "border-[#65DDF5]/75"}`} />
          <span aria-hidden="true" className={`pointer-events-none absolute -bottom-px -right-px h-3 w-3 border-b border-r ${isLight ? "border-[#0284C7]/75" : "border-[#65DDF5]/75"}`} />

          {/* Node bar */}
          <div className="mb-5 flex items-center justify-between gap-2">
            <span className={`mono-label text-[10px] ${isLight ? "text-[#0369A1]" : "text-[#65DDF5]"}`}>
              SECURE ACCESS NODE
            </span>
            <span
              className={`font-mono-tabular border px-2 py-0.5 text-[9px] tracking-[0.14em] uppercase ${
                isLight
                  ? "border-[#CBD7E6] bg-[#F1F5F9] text-[#334155]"
                  : "border-[#1B2C3E] bg-[#070D16] text-[#9BB2C7]"
              }`}
            >
              {mode === "register" ? "NEW OPERATOR" : "KEYSTORE ACTIVE"}
            </span>
          </div>

          <h1 className="font-serif-editorial text-3xl font-medium tracking-tight sm:text-[2.15rem]">
            {mode === "register" ? "Create operator access" : "Welcome back"}
          </h1>
          <p className={`mt-1.5 mb-5 text-sm leading-relaxed ${isLight ? "text-[#475569]" : "text-[#8DA5BB]"}`}>
            {mode === "register"
              ? "Register an operator identifier and access key on this node."
              : "Sign in with your operator credentials to access the secure network terminal."}
          </p>

          {formError && (
            <div
              role="alert"
              className={`mb-4 border px-3 py-2 text-xs ${
                isLight
                  ? "border-[#DC2626]/45 bg-[#FEF2F2] text-[#B91C1C]"
                  : "border-[#F17E86]/60 bg-[#F17E86]/10 text-[#F17E86]"
              }`}
            >
              {formError}
            </div>
          )}

          {statusMessage && (
            <div
              role="status"
              className={`mb-4 border px-3 py-2 text-xs ${
                isLight
                  ? "border-[#0F766E]/45 bg-[#F0FDFA] text-[#0F766E]"
                  : "border-[#5EDAC0]/60 bg-[#5EDAC0]/10 text-[#5EDAC0]"
              }`}
            >
              {statusMessage}
            </div>
          )}

          <form onSubmit={handleSubmit} noValidate className="space-y-4">
            <div>
              <label
                htmlFor="auth-email"
                className={`mono-label mb-1.5 block text-[10px] ${isLight ? "text-[#334155]" : "text-[#9BB2C7]"}`}
              >
                Email address or username
              </label>
              <input
                id="auth-email"
                name="identifier"
                type="text"
                autoComplete="username"
                required
                disabled={busy}
                value={identifier}
                onChange={(e) => {
                  setIdentifier(e.target.value);
                  if (identifierError) setIdentifierError(validateIdentifier(e.target.value));
                  if (formError) setFormError(null);
                }}
                onBlur={() => {
                  if (identifier.trim()) setIdentifierError(validateIdentifier(identifier));
                }}
                placeholder="operator@observatory.org"
                aria-invalid={identifierError !== null}
                aria-describedby={identifierError ? "auth-email-error" : undefined}
                className={`w-full rounded-xs border px-3.5 py-2.5 text-sm transition-colors duration-200 outline-none disabled:opacity-60 ${
                  identifierError
                    ? isLight
                      ? "border-[#DC2626] bg-white text-[#0F172A] focus:ring-2 focus:ring-[#DC2626]/20"
                      : "border-[#F17E86] bg-[#070D16]/90 text-[#DCEAF4] focus:ring-1 focus:ring-[#F17E86]/35"
                    : isLight
                      ? "border-[#CBD7E6] bg-white text-[#0F172A] placeholder-[#94A3B8] focus:border-[#0284C7] focus:ring-2 focus:ring-[#0284C7]/15"
                      : "border-[#1B2C3E] bg-[#070D16]/90 text-[#DCEAF4] placeholder-[#4B637A] focus:border-[#65DDF5] focus:ring-1 focus:ring-[#65DDF5]/25"
                }`}
              />
              {identifierError && (
                <p id="auth-email-error" className={`mt-1 text-xs ${isLight ? "text-[#DC2626]" : "text-[#F17E86]"}`}>
                  {identifierError}
                </p>
              )}
            </div>

            <div>
              <label
                htmlFor="auth-password"
                className={`mono-label mb-1.5 block text-[10px] ${isLight ? "text-[#334155]" : "text-[#9BB2C7]"}`}
              >
                Password
              </label>
              <div className="relative">
                <input
                  id="auth-password"
                  name="password"
                  type={showPassword ? "text" : "password"}
                  autoComplete={mode === "register" ? "new-password" : "current-password"}
                  required
                  disabled={busy}
                  value={password}
                  onChange={(e) => {
                    setPassword(e.target.value);
                    if (passwordError) setPasswordError(validatePassword(e.target.value));
                    if (formError) setFormError(null);
                  }}
                  placeholder="Minimum 6 characters"
                  aria-invalid={passwordError !== null}
                  aria-describedby={passwordError ? "auth-password-error" : undefined}
                  className={`w-full rounded-xs border py-2.5 pr-16 pl-3.5 text-sm transition-colors duration-200 outline-none disabled:opacity-60 ${
                    passwordError
                      ? isLight
                        ? "border-[#DC2626] bg-white text-[#0F172A] focus:ring-2 focus:ring-[#DC2626]/20"
                        : "border-[#F17E86] bg-[#070D16]/90 text-[#DCEAF4] focus:ring-1 focus:ring-[#F17E86]/35"
                      : isLight
                        ? "border-[#CBD7E6] bg-white text-[#0F172A] placeholder-[#94A3B8] focus:border-[#0284C7] focus:ring-2 focus:ring-[#0284C7]/15"
                        : "border-[#1B2C3E] bg-[#070D16]/90 text-[#DCEAF4] placeholder-[#4B637A] focus:border-[#65DDF5] focus:ring-1 focus:ring-[#65DDF5]/25"
                  }`}
                />
                <button
                  type="button"
                  onClick={() => setShowPassword((v) => !v)}
                  aria-label={showPassword ? "Hide password" : "Show password"}
                  aria-pressed={showPassword}
                  disabled={busy}
                  className={`absolute inset-y-0 right-0 inline-flex cursor-pointer items-center gap-1.5 px-3 text-xs transition-colors ${
                    isLight
                      ? "text-[#475569] hover:text-[#0369A1]"
                      : "text-[#7F97AE] hover:text-[#65DDF5]"
                  }`}
                >
                  <EyeIcon open={showPassword} />
                  <span>{showPassword ? "Hide" : "Show"}</span>
                </button>
              </div>
              {passwordError && (
                <p id="auth-password-error" className={`mt-1 text-xs ${isLight ? "text-[#DC2626]" : "text-[#F17E86]"}`}>
                  {passwordError}
                </p>
              )}
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
              <label className={`inline-flex cursor-pointer items-center gap-2 select-none ${isLight ? "text-[#334155]" : "text-[#9BB2C7]"}`}>
                <input
                  id="auth-remember"
                  type="checkbox"
                  checked={rememberMe}
                  disabled={busy}
                  onChange={(e) => setRememberMe(e.target.checked)}
                  className={`h-3.5 w-3.5 cursor-pointer ${isLight ? "accent-[#0369A1]" : "accent-[#65DDF5]"}`}
                />
                <span>Remember Me</span>
              </label>

              <button
                type="button"
                onClick={() => {
                  setForgotMessage(null);
                  setForgotOpen((v) => !v);
                }}
                className={`cursor-pointer font-medium transition-colors hover:underline ${
                  isLight ? "text-[#0369A1]" : "text-[#65DDF5]"
                }`}
              >
                Forgot Password?
              </button>
            </div>

            <button
              type="submit"
              disabled={busy}
              className={`font-mono-tabular flex w-full cursor-pointer items-center justify-center gap-2 rounded-xs border px-4 py-2.5 text-xs tracking-[0.16em] uppercase transition-all duration-200 disabled:cursor-wait disabled:opacity-65 ${
                isLight
                  ? "border-[#0369A1] bg-[#0369A1] text-white hover:bg-[#075985] focus:ring-2 focus:ring-[#0369A1]/35"
                  : "border-[#65DDF5]/75 bg-[#65DDF5]/15 text-[#DCEAF4] hover:bg-[#65DDF5]/25 hover:shadow-[0_0_24px_rgba(101,221,245,0.18)] focus:ring-2 focus:ring-[#65DDF5]/40"
              }`}
            >
              {busy ? (
                <>
                  <span className="h-2 w-2 rounded-full bg-current motion-safe:animate-ping" aria-hidden="true" />
                  <span>{mode === "register" ? "Creating Account…" : "Authenticating…"}</span>
                </>
              ) : (
                <span>{mode === "register" ? "Create Account & Sign In" : "Sign In"}</span>
              )}
            </button>

            <div className="flex items-center gap-3 py-0.5" aria-hidden="true">
              <div className={`h-px flex-1 ${isLight ? "bg-[#E2E8F0]" : "bg-[#1B2C3E]"}`} />
              <span className={`font-mono-tabular text-[10px] tracking-[0.16em] uppercase ${isLight ? "text-[#64748B]" : "text-[#5D758D]"}`}>
                Or Continue With
              </span>
              <div className={`h-px flex-1 ${isLight ? "bg-[#E2E8F0]" : "bg-[#1B2C3E]"}`} />
            </div>

            <button
              type="button"
              onClick={handleGoogleSignIn}
              disabled={busy}
              className={`flex w-full cursor-pointer items-center justify-center gap-2.5 rounded-xs border px-4 py-2.5 text-xs font-medium transition-colors duration-200 disabled:cursor-wait disabled:opacity-65 ${
                isLight
                  ? "border-[#CBD7E6] bg-[#F8FAFC] text-[#0F172A] hover:border-[#94A3B8] hover:bg-[#F1F5F9]"
                  : "border-[#1B2C3E] bg-[#070D16]/85 text-[#DCEAF4] hover:border-[#37536E] hover:bg-[#0C1724]"
              }`}
            >
              <GoogleMark />
              <span>Continue with Google</span>
            </button>
          </form>

          {forgotOpen && (
            <div
              role="region"
              aria-live="polite"
              className={`mt-4 border p-3.5 text-xs leading-relaxed ${
                isLight
                  ? "border-[#CBD7E6] bg-[#F8FAFC] text-[#334155]"
                  : "border-[#1B2C3E] bg-[#070D16]/90 text-[#9BB2C7]"
              }`}
            >
              <div className="space-y-2">
                <p>Check your registered operator status or create a fresh local credential.</p>
                <button
                  type="button"
                  onClick={handleForgotLookup}
                  className={`mono-label cursor-pointer text-[10px] hover:underline ${
                    isLight ? "text-[#0369A1]" : "text-[#65DDF5]"
                  }`}
                >
                  Check Account Status →
                </button>
                {forgotMessage && (
                  <p className={isLight ? "text-[#0F766E]" : "text-[#5EDAC0]"}>{forgotMessage}</p>
                )}
              </div>
            </div>
          )}

          <div
            className={`mt-5 flex items-center justify-between border-t pt-4 text-xs ${
              isLight ? "border-[#E2E8F0] text-[#475569]" : "border-[#1B2C3E] text-[#7F97AE]"
            }`}
          >
            <span>{mode === "register" ? "Already have an account?" : "New to World Model IDS?"}</span>
            <button
              type="button"
              onClick={() => {
                setFormError(null);
                setStatusMessage(null);
                setForgotOpen(false);
                setMode((cur) => (cur === "signin" ? "register" : "signin"));
              }}
              className={`mono-label cursor-pointer text-[10px] hover:underline ${
                isLight ? "text-[#0369A1]" : "text-[#65DDF5]"
              }`}
            >
              {mode === "register" ? "Back to Sign In" : "Create Account"}
            </button>
          </div>
        </section>
      </main>

      {/* Minimal Footer */}
      <footer
        className={`relative z-10 mx-auto flex w-full max-w-[1200px] flex-wrap items-center justify-between gap-2 px-5 pb-5 text-[10px] sm:px-8 sm:pb-10 ${
          isLight ? "text-[#475569]" : "text-[#667D94]"
        }`}
      >
        <span className="font-mono-tabular tracking-[0.14em] uppercase">
          © 2026 WORLD MODEL IDS · SECURE ACCESS NODE
        </span>
        <button
          type="button"
          onClick={() => navigate("overview")}
          className={`font-mono-tabular cursor-pointer tracking-[0.14em] uppercase hover:underline ${
            isLight ? "text-[#0369A1]" : "text-[#65DDF5]/85"
          }`}
        >
          Research Observatory Workspace →
        </button>
      </footer>
    </div>
  );
}
