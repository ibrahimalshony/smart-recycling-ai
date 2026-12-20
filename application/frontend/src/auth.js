import { createAuthClient } from "@neon/auth";

const configuredAuthUrl = String(
  import.meta.env.VITE_NEON_AUTH_URL || ""
).trim();

export const authEnabled = Boolean(configuredAuthUrl);
export const authClient = authEnabled
  ? createAuthClient(configuredAuthUrl)
  : null;

export function extractAuthUser(result) {
  return (
    result?.data?.user ||
    result?.data?.session?.user ||
    result?.user ||
    null
  );
}

export async function getAuthSessionUser() {
  if (!authClient) return null;

  const result = await authClient.getSession();
  if (result?.error) {
    throw new Error(result.error.message || "Unable to restore your account session.");
  }

  return extractAuthUser(result);
}

export async function getAuthAccessToken() {
  if (!authClient) {
    throw new Error("Account authentication is not configured for this build.");
  }

  // Neon Managed Auth's documented JWT contract is .token() -> data.token.
  const result = await authClient.token();
  if (result?.error) {
    throw new Error(result.error.message || "Unable to obtain an account access token.");
  }

  const token = result?.data?.token;
  if (typeof token !== "string" || !token.trim()) {
    throw new Error("Your account session has expired. Please sign in again.");
  }

  return token;
}
