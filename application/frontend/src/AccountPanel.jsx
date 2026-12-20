import { useState } from "react";
import { authClient } from "./auth.js";

export default function AccountPanel({
  user,
  onClose,
  onAuthenticated,
  onSignedOut,
}) {
  const [mode, setMode] = useState("sign-in");
  const [name, setName] = useState("");
  const [email, setEmail] = useState(user?.email || "");
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  async function handleSubmit(event) {
    event.preventDefault();
    if (busy || !authClient) return;

    setBusy(true);
    setError("");

    try {
      const result = mode === "sign-up"
        ? await authClient.signUp.email({
            name: name.trim(),
            email: email.trim(),
            password,
          })
        : await authClient.signIn.email({
            email: email.trim(),
            password,
          });

      if (result?.error) {
        throw new Error(result.error.message || "Authentication failed.");
      }

      const sessionResult = await authClient.getSession();
      if (sessionResult?.error) {
        throw new Error(
          sessionResult.error.message || "Unable to load the signed-in account."
        );
      }

      const signedInUser =
        sessionResult?.data?.user ||
        sessionResult?.data?.session?.user ||
        result?.data?.user ||
        null;

      if (!signedInUser?.id) {
        throw new Error(
          "Authentication was accepted, but no active account session was returned."
        );
      }

      await onAuthenticated(signedInUser);
    } catch (authError) {
      setError(authError?.message || "Unable to complete authentication.");
    } finally {
      setBusy(false);
    }
  }

  async function handleSignOut() {
    if (busy || !authClient) return;

    setBusy(true);
    setError("");

    try {
      const result = await authClient.signOut();
      if (result?.error) {
        throw new Error(result.error.message || "Unable to sign out.");
      }
      await onSignedOut();
    } catch (authError) {
      setError(authError?.message || "Unable to sign out.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div
      className="account-modal-backdrop"
      role="presentation"
      onMouseDown={event => {
        if (event.target === event.currentTarget && !busy) onClose();
      }}
    >
      <section
        className="account-modal"
        role="dialog"
        aria-modal="true"
        aria-labelledby="account-dialog-title"
      >
        <button
          className="account-modal-close"
          type="button"
          onClick={onClose}
          disabled={busy}
          aria-label="Close account panel"
        >
          ×
        </button>

        {user ? (
          <>
            <div className="account-modal-eyebrow">YOUR ACCOUNT</div>
            <h2 id="account-dialog-title">Signed in</h2>
            <p className="account-modal-description">
              Your saved predictions are linked to this verified account.
            </p>
            <div className="account-user-card">
              <strong>{user.name || "Smart Recycling user"}</strong>
              <span>{user.email}</span>
            </div>
            {error && <p className="account-form-error" role="alert">{error}</p>}
            <button
              className="account-submit"
              type="button"
              onClick={handleSignOut}
              disabled={busy}
            >
              {busy ? "Please wait…" : "Sign out"}
            </button>
          </>
        ) : (
          <>
            <div className="account-modal-eyebrow">SMART RECYCLING ACCOUNT</div>
            <h2 id="account-dialog-title">
              {mode === "sign-in" ? "Welcome back" : "Create your account"}
            </h2>
            <p className="account-modal-description">
              {mode === "sign-in"
                ? "Sign in to access prediction history saved to your account."
                : "Create an account to keep your prediction history across devices."}
            </p>

            <form className="account-form" onSubmit={handleSubmit}>
              {mode === "sign-up" && (
                <label>
                  Full name
                  <input
                    autoComplete="name"
                    value={name}
                    onChange={event => setName(event.target.value)}
                    maxLength={120}
                    required
                  />
                </label>
              )}

              <label>
                Email address
                <input
                  type="email"
                  autoComplete="email"
                  value={email}
                  onChange={event => setEmail(event.target.value)}
                  maxLength={254}
                  required
                />
              </label>

              <label>
                Password
                <input
                  type="password"
                  autoComplete={mode === "sign-in" ? "current-password" : "new-password"}
                  value={password}
                  onChange={event => setPassword(event.target.value)}
                  minLength={8}
                  maxLength={128}
                  required
                />
              </label>

              {error && <p className="account-form-error" role="alert">{error}</p>}

              <button className="account-submit" type="submit" disabled={busy}>
                {busy
                  ? "Please wait…"
                  : mode === "sign-in"
                  ? "Sign in"
                  : "Create account"}
              </button>
            </form>

            <p className="account-mode-switch">
              {mode === "sign-in" ? "New to Smart Recycling?" : "Already have an account?"}
              {" "}
              <button
                type="button"
                onClick={() => {
                  setMode(current => current === "sign-in" ? "sign-up" : "sign-in");
                  setError("");
                }}
                disabled={busy}
              >
                {mode === "sign-in" ? "Create account" : "Sign in"}
              </button>
            </p>
          </>
        )}
      </section>
    </div>
  );
}
