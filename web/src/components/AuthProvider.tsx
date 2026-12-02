"use client";

import { createContext, useCallback, useContext, useEffect, useRef, useState, type ReactNode } from "react";
import { usePathname, useRouter } from "next/navigation";
import { BillingDrawer } from "@/components/BillingDrawer";
import { api, setUnauthorizedHandler, subscribeBillingAlerts } from "@/lib/api";
import { ACCESS_TOKEN_STORAGE_KEY, clearAccessToken, getAccessToken, setAccessToken } from "@/lib/auth-storage";
import type { AuthMethod, AuthResponse, LoginRequest, QuotaAlertState, RegisterRequest, TenantRecord, UserRecord } from "@/types/api";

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
  billingOpen: boolean;
  openBillingDrawer: (packageId?: string) => void;
  closeBillingDrawer: () => void;
  quotaAlert: QuotaAlertState | null;
  dismissQuotaAlert: () => void;
  billingRevision: number;
  refreshBilling: (creditConfirmed?: boolean) => Promise<void>;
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
  const [billingDrawer, setBillingDrawer] = useState<{ authRevision: number; packageId?: string } | null>(null);
  const [billingRevision, setBillingRevision] = useState(0);
  const [billingAlert, setBillingAlert] = useState<{ alert: QuotaAlertState; token: string | null } | null>(null);
  const sessionRequest = useRef<AbortController | null>(null);
  const pathname = usePathname();
  const router = useRouter();
  const billingOpen = billingDrawer?.authRevision === session.authRevision;
  const quotaAlert = billingAlert?.token === session.token ? billingAlert.alert : null;

  const dismissQuotaAlert = useCallback(() => setBillingAlert(null), []);
  const closeBillingDrawer = useCallback(() => setBillingDrawer(null), []);

  function openBillingDrawer(packageId?: string) {
    setBillingDrawer({ authRevision: session.authRevision, packageId });
    setBillingRevision((previous) => previous + 1);
  }

  const resetSession = useCallback(() => {
    sessionRequest.current?.abort();
    setBillingAlert(null);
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
      return me;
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

  useEffect(() => subscribeBillingAlerts((alert, token) => {
    setBillingAlert({ alert, token });
  }), []);

  useEffect(() => {
    setUnauthorizedHandler(() => {
      resetSession();
      const currentPath = window.location.pathname;
      if (currentPath !== "/login" && currentPath !== "/pricing") {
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
      setBillingAlert(null);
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
    setBillingAlert(null);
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

  async function refreshBilling(creditConfirmed = false) {
    const { token, tenant } = session;
    if (token !== getAccessToken()) return;
    function clearQuotaExhaustion() {
      setBillingAlert((current) => current?.token === token && current.alert.status === 402 ? null : current);
    }

    if (creditConfirmed) clearQuotaExhaustion();
    setBillingRevision((previous) => previous + 1);
    if (token) {
      const me = await validateSession(token, false);
      if (me && tenant && me.tenant.token_balance > tenant.token_balance) clearQuotaExhaustion();
    }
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
      billingOpen,
      openBillingDrawer,
      closeBillingDrawer,
      quotaAlert,
      dismissQuotaAlert,
      billingRevision,
      refreshBilling,
    }}>
      {children}
      <BillingDrawer
        key={session.authRevision}
        open={billingOpen}
        selectedPackageId={billingOpen ? billingDrawer?.packageId : undefined}
        onClose={closeBillingDrawer}
        token={session.token}
        canManage={session.user?.role === "owner" || session.user?.role === "admin"}
        billingRevision={billingRevision}
        refreshBilling={refreshBilling}
      />
    </AuthContext.Provider>
  );
}

export function useAuth(): AuthContextValue {
  const auth = useContext(AuthContext);
  if (!auth) throw new Error("useAuth requires AuthProvider");
  return auth;
}
