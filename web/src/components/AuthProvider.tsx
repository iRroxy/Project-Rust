"use client";

import { createContext, useCallback, useContext, useEffect, useRef, useState, type ReactNode } from "react";
import { usePathname, useRouter } from "next/navigation";
import { api, setUnauthorizedHandler } from "@/lib/api";
import { ACCESS_TOKEN_STORAGE_KEY, clearAccessToken, getAccessToken, setAccessToken } from "@/lib/auth-storage";
import type { AuthMethod, AuthResponse, LoginRequest, RegisterRequest, TenantRecord, UserRecord } from "@/types/api";

interface Session {
  status: "loading" | "authenticated" | "anonymous";
  token: string | null;
  tenant: TenantRecord | null;
  user: UserRecord | null;
  authMethod: AuthMethod | null;
  authRevision: number;
}

interface AuthContextValue extends Session {
  isRedirecting: boolean;
  restoreFailed: boolean;
  login: (payload: LoginRequest) => Promise<void>;
  register: (payload: RegisterRequest) => Promise<void>;
  logout: () => void;
  refreshSession: () => Promise<void>;
}

const emptySession = {
  status: "anonymous",
  token: null,
  tenant: null,
  user: null,
  authMethod: null,
} as const;

const AuthContext = createContext<AuthContextValue | null>(null);

export function AuthProvider({ children }: { children: ReactNode }) {
  const [session, setSession] = useState<Session>({ ...emptySession, status: "loading", authRevision: 0 });
  const [redirectFrom, setRedirectFrom] = useState<string | null>(null);
  const [restoreFailed, setRestoreFailed] = useState(false);
  const sessionRequest = useRef<AbortController | null>(null);
  const pathname = usePathname();
  const router = useRouter();

  const resetSession = useCallback(() => {
    sessionRequest.current?.abort();
    setRestoreFailed(false);
    setSession((previous) => ({ ...emptySession, authRevision: previous.authRevision + 1 }));
  }, []);

  const validateSession = useCallback(async (token: string, restoring: boolean) => {
    sessionRequest.current?.abort();
    const controller = new AbortController();
    sessionRequest.current = controller;
    if (restoring) setRestoreFailed(false);

    try {
      const me = await api.me(controller.signal);
      if (controller.signal.aborted || token !== getAccessToken()) return;
      setSession((previous) => ({
        status: "authenticated",
        token,
        tenant: me.tenant,
        user: me.user ?? null,
        authMethod: me.auth_method,
        authRevision: previous.authRevision,
      }));
    } catch (error) {
      if (controller.signal.aborted || token !== getAccessToken()) return;
      if (!restoring) throw error;

      // Keep the credential available for retry after a transient failure.
      setRestoreFailed(true);
    } finally {
      if (sessionRequest.current === controller) sessionRequest.current = null;
    }
  }, []);

  useEffect(() => {
    setRedirectFrom((previous) => previous === pathname ? previous : null);
  }, [pathname]);

  useEffect(() => {
    setUnauthorizedHandler(() => {
      resetSession();
      const currentPath = window.location.pathname;
      if (currentPath !== "/login") {
        setRedirectFrom(currentPath);
        router.replace(`/login?next=${encodeURIComponent(currentPath || "/")}&reason=expired`);
      }
    });
    return () => setUnauthorizedHandler(null);
  }, [resetSession, router]);

  useEffect(() => {
    const token = getAccessToken();
    if (token) {
      void validateSession(token, true);
    } else {
      setSession((previous) => ({ ...emptySession, authRevision: previous.authRevision }));
    }

    function syncSession(event: StorageEvent) {
      if (event.storageArea && event.storageArea !== window.localStorage) return;
      if (event.key !== ACCESS_TOKEN_STORAGE_KEY && event.key !== null) return;
      const token = getAccessToken();
      if (!token) {
        resetSession();
        return;
      }
      setSession((previous) => ({
        ...emptySession,
        status: "loading",
        authRevision: previous.authRevision + 1,
      }));
      void validateSession(token, true);
    }

    window.addEventListener("storage", syncSession);
    return () => {
      window.removeEventListener("storage", syncSession);
      sessionRequest.current?.abort();
    };
  }, [resetSession, validateSession]);

  function startSession(response: AuthResponse) {
    setAccessToken(response.access_token);
    sessionRequest.current?.abort();
    setRedirectFrom(null);
    setRestoreFailed(false);
    setSession((previous) => ({
      status: "authenticated",
      token: response.access_token,
      tenant: response.tenant,
      user: response.user,
      authMethod: "jwt",
      authRevision: previous.authRevision + 1,
    }));
  }

  async function login(payload: LoginRequest) {
    startSession(await api.login(payload));
  }

  async function register(payload: RegisterRequest) {
    startSession(await api.register(payload));
  }

  function logout() {
    clearAccessToken();
    resetSession();
    setRedirectFrom(pathname);
    router.replace("/login");
  }

  async function refreshSession() {
    const token = getAccessToken();
    if (token) await validateSession(token, session.status === "loading");
  }

  return (
    <AuthContext.Provider value={{
      ...session,
      isRedirecting: redirectFrom !== null && redirectFrom === pathname,
      restoreFailed,
      login,
      register,
      logout,
      refreshSession,
    }}>
      {children}
    </AuthContext.Provider>
  );
}

export function useAuth(): AuthContextValue {
  const auth = useContext(AuthContext);
  if (!auth) throw new Error("useAuth requires AuthProvider");
  return auth;
}
