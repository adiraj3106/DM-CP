// ═══════════════════════════════════════════════════════════════════════════════
// AgriGuard — Claims Context & State Management
// Central state store for claims data, filtering, sorting, and selection.
// Fetches live data from the FastAPI backend at startup and on-demand.
// ═══════════════════════════════════════════════════════════════════════════════

import {
  createContext,
  useContext,
  useReducer,
  useCallback,
  useMemo,
  useEffect,
  useRef,
  type ReactNode,
} from 'react';

import type {
  AgriGuardClaim,
  ClaimsContextState,
  FilterState,
  SortConfig,
  SortField,
  SortDirection,
  RiskTier,
  NetworkGraph,
  NetworkNode,
  NetworkEdge,
} from '../types';

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000';

// ─── API Response Interfaces ────────────────────────────────────────────────

interface ApiClaimSummary {
  claim_id: string;
  farmer_name: string;
  assessor_name: string;
  crop_type: string;
  claimed_payout_amount: number;
  claim_date: string;
  risk_score: number;
  gnn_risk_score?: number | null;
  nlp_risk_score?: number | null;
  cv_risk_score?: number | null;
  triage_tier: 'approve' | 'review' | 'investigate';
  policy_number: string; farmer_id: string; assessor_id: string; district: string; taluka: string; zone_id: string;
  peril_type: string; claimed_damage_pct: number; insured_acres: number; estimated_coverage: number;
  inspection_date: string; crop_year: number; gnn_available: boolean; risk_flag: number;
}

interface ApiClaimDetail extends ApiClaimSummary {
  explainability: {
    graph_note: string;
  };
  proof_trace?: string[];
  rules_fired?: string[];
  evidence_note?: string;
}

interface ApiNetworkNode {
  id: string;
  label: string;
  kind: string;
  risk_score?: number | null;
  triage_tier?: string | null;
}

interface ApiNetworkEdge {
  source: string;
  target: string;
  relationship: string;
  weight: number;
  is_anomalous: boolean;
}

interface ApiNetworkGraph {
  nodes: ApiNetworkNode[];
  edges: ApiNetworkEdge[];
}

// ─── API to Domain Mappers ──────────────────────────────────────────────────

function mapApiSummaryToClaim(item: ApiClaimSummary): AgriGuardClaim {
  const composite = item.risk_score / 100.0;
  const gnnScore = item.gnn_risk_score ?? item.risk_score;
  const tier: RiskTier =
    item.triage_tier === 'approve' ? 'safe' : (item.triage_tier as RiskTier);

  return {
    metadata: {
      claimId: item.claim_id,
      policyNumber: item.policy_number,
      policyType: 'PMFBY',
      policyValueInr: item.estimated_coverage,
      claimAmountInr: item.claimed_payout_amount,
      claimedDamagePct: item.claimed_damage_pct,
      farmerId: item.farmer_id,
      farmerName: item.farmer_name,
      assessorId: item.assessor_id,
      assessorName: item.assessor_name,
      cropType: (item.crop_type || 'Wheat') as any,
      perilType: item.peril_type as any,
      lossReportDate: item.claim_date,
      inspectionDate: item.inspection_date,
      cropYear: item.crop_year,
      parcel: {
        district: item.district,
        taluka: item.taluka,
        stateAbbrev: 'MH',
        cluTractId: item.zone_id,
        insuredAcres: item.insured_acres,
      },
    },
    riskScore: {
      composite,
      tier,
      pillars: {
        gnn: {
          raw: gnnScore / 100.0,
        },
      },
    },
    modelScores: {
      gnn: item.gnn_risk_score ?? item.risk_score,
      nlp: item.nlp_risk_score ?? null,
      cv: item.cv_risk_score ?? null,
    },
    anomalies: gnnScore >= 40 ? [
      {
        pillar: 'gnn',
        severity: tier === 'investigate' ? 'critical' : tier === 'review' ? 'high' : 'low',
        title: 'GraphSAGE risk finding',
        description: `GraphSAGE score ${gnnScore.toFixed(1)}/100; combined model score ${item.risk_score.toFixed(1)}/100 (${item.triage_tier}).`,
        sharedAssessorFlag: false,
        assessorClaimCountInCounty24Mo: 0,
        multiClaimProximityKm: 0,
        assessorFarmerLinkCount: 0,
        communityClusterId: `MH-${item.zone_id}`,
      },
    ] : [],
    riskFlag: item.risk_flag,
    proofTrace: [],
    rulesFired: [],
    lastAnalyzedAt: `${item.claim_date}T10:00:00Z`,
    investigatorNotes: '',
    isPinned: false,
  };
}

function updateClaimWithDetail(claim: AgriGuardClaim, detail: ApiClaimDetail): AgriGuardClaim {
  const gnnNote = detail.explainability?.graph_note;

  return {
    ...claim,
    proofTrace: detail.proof_trace || [],
    rulesFired: detail.rules_fired || [],
    riskFlag: detail.risk_flag,
    anomalies: claim.anomalies.map((a) => {
      if (a.pillar === 'gnn' && gnnNote) {
        return { ...a, description: gnnNote };
      }
      return a;
    }),
  };
}

function mapApiGraphToNetworkGraph(apiGraph: ApiNetworkGraph): NetworkGraph {
  const nodes: NetworkNode[] = apiGraph.nodes.map((n) => {
    const tier: RiskTier | null = n.triage_tier
      ? n.triage_tier === 'approve'
        ? 'safe'
        : (n.triage_tier as RiskTier)
      : null;
    return {
      id: n.id,
      label: n.label,
      kind: n.kind === 'zone' ? 'farmland' : (n.kind as any),
      riskTier: tier,
      riskScore: typeof n.risk_score === 'number' ? n.risk_score / 100.0 : null,
      communityClusterId: null,
    };
  });

  const edges: NetworkEdge[] = apiGraph.edges.map((e) => ({
    source: e.source,
    target: e.target,
    kind: (e.relationship === 'verified_by' ? 'assessed_by' : e.relationship) as any,
    weight: typeof e.weight === 'number' ? e.weight : 1.0,
    isAnomalous: !!e.is_anomalous,
  }));

  return { nodes, edges };
}

/** Fallback local network graph generator if network request is pending */
export function buildNetworkGraphForClaim(claim: AgriGuardClaim): NetworkGraph {
  const { metadata, riskScore, anomalies } = claim;
  const gnnAnomaly = anomalies.find((a) => a.pillar === 'gnn') as
    | Extract<(typeof anomalies)[number], { pillar: 'gnn' }>
    | undefined;

  const nodes: NetworkGraph['nodes'] = [
    {
      id: metadata.claimId,
      label: metadata.claimId,
      kind: 'claim',
      riskTier: riskScore.tier,
      riskScore: riskScore.composite,
      communityClusterId: gnnAnomaly?.communityClusterId ?? null,
    },
    {
      id: metadata.farmerId,
      label: metadata.farmerName,
      kind: 'farmer',
      riskTier: null,
      riskScore: null,
      communityClusterId: gnnAnomaly?.communityClusterId ?? null,
    },
    {
      id: metadata.assessorId,
      label: metadata.assessorName,
      kind: 'assessor',
      riskTier: null,
      riskScore: null,
      communityClusterId: gnnAnomaly?.communityClusterId ?? null,
    },
    {
      id: metadata.parcel.cluTractId,
      label: `${metadata.parcel.stateAbbrev} - ${metadata.parcel.district} (${metadata.parcel.insuredAcres} ac)`,
      kind: 'farmland',
      riskTier: null,
      riskScore: null,
      communityClusterId: null,
    },
  ];

  const edges: NetworkGraph['edges'] = [
    {
      source: metadata.claimId,
      target: metadata.farmerId,
      kind: 'filed_by',
      weight: 1.0,
      isAnomalous: false,
    },
    {
      source: metadata.claimId,
      target: metadata.assessorId,
      kind: 'assessed_by',
      weight: 1.0,
      isAnomalous: gnnAnomaly?.sharedAssessorFlag ?? false,
    },
    {
      source: metadata.claimId,
      target: metadata.parcel.cluTractId,
      kind: 'located_on',
      weight: 1.0,
      isAnomalous: false,
    },
    {
      source: metadata.farmerId,
      target: metadata.parcel.cluTractId,
      kind: 'owns',
      weight: 0.9,
      isAnomalous: false,
    },
  ];

  return { nodes, edges };
}

// ─── Reducer Actions ────────────────────────────────────────────────────────

type ClaimsAction =
  | { type: 'SET_CLAIMS'; payload: AgriGuardClaim[] }
  | { type: 'UPDATE_CLAIM'; payload: AgriGuardClaim }
  | { type: 'SELECT_CLAIM'; payload: string | null }
  | { type: 'SET_NETWORK_GRAPH'; payload: NetworkGraph | null }
  | { type: 'SET_LOADING'; payload: boolean }
  | { type: 'SET_ERROR'; payload: string | null }
  | { type: 'UPDATE_FILTERS'; payload: Partial<FilterState> }
  | { type: 'RESET_FILTERS' }
  | { type: 'SET_SORT'; payload: SortConfig }
  | { type: 'TOGGLE_SORT_DIRECTION' }
  | { type: 'TOGGLE_DETAIL_PANEL'; payload?: boolean }
  | { type: 'TOGGLE_NETWORK_PANEL'; payload?: boolean }
  | { type: 'TOGGLE_PIN_CLAIM'; payload: string }
  | { type: 'SET_INVESTIGATOR_NOTES'; payload: { claimId: string; notes: string } };

// ─── Default State ──────────────────────────────────────────────────────────

const DEFAULT_FILTERS: FilterState = {
  searchQuery: '',
  tiers: [],
  cropTypes: [],
  perilTypes: [],
  minCompositeScore: 0,
  maxCompositeScore: 1,
  pinnedOnly: false,
};

const DEFAULT_SORT: SortConfig = {
  field: 'composite',
  direction: 'desc',
};

const INITIAL_STATE: ClaimsContextState = {
  claims: [],
  selectedClaimId: null,
  activeNetworkGraph: null,
  isLoading: true,
  error: null,
  filters: DEFAULT_FILTERS,
  sort: DEFAULT_SORT,
  isDetailPanelOpen: false,
  isNetworkPanelOpen: false,
};

// ─── Reducer ────────────────────────────────────────────────────────────────

function claimsReducer(
  state: ClaimsContextState,
  action: ClaimsAction
): ClaimsContextState {
  switch (action.type) {
    case 'SET_CLAIMS': {
      const selectedId =
        state.selectedClaimId && action.payload.some((c) => c.metadata.claimId === state.selectedClaimId)
          ? state.selectedClaimId
          : action.payload[0]?.metadata.claimId ?? null;
      const selectedClaim = action.payload.find((c) => c.metadata.claimId === selectedId);
      return {
        ...state,
        claims: action.payload,
        selectedClaimId: selectedId,
        activeNetworkGraph: selectedClaim ? buildNetworkGraphForClaim(selectedClaim) : null,
        isLoading: false,
        error: null,
      };
    }

    case 'UPDATE_CLAIM':
      return {
        ...state,
        claims: state.claims.map((c) =>
          c.metadata.claimId === action.payload.metadata.claimId ? action.payload : c
        ),
      };

    case 'SELECT_CLAIM': {
      if (action.payload === null) {
        return {
          ...state,
          selectedClaimId: null,
          activeNetworkGraph: null,
          isDetailPanelOpen: false,
        };
      }
      const claim = state.claims.find((c) => c.metadata.claimId === action.payload);
      return {
        ...state,
        selectedClaimId: action.payload,
        activeNetworkGraph: claim ? buildNetworkGraphForClaim(claim) : null,
        isDetailPanelOpen: state.isNetworkPanelOpen ? false : true,
      };
    }

    case 'SET_NETWORK_GRAPH':
      return { ...state, activeNetworkGraph: action.payload };

    case 'SET_LOADING':
      return { ...state, isLoading: action.payload };

    case 'SET_ERROR':
      return { ...state, error: action.payload, isLoading: false };

    case 'UPDATE_FILTERS':
      return {
        ...state,
        filters: { ...state.filters, ...action.payload },
      };

    case 'RESET_FILTERS':
      return { ...state, filters: DEFAULT_FILTERS };

    case 'SET_SORT':
      return { ...state, sort: action.payload };

    case 'TOGGLE_SORT_DIRECTION':
      return {
        ...state,
        sort: {
          ...state.sort,
          direction: state.sort.direction === 'asc' ? 'desc' : 'asc',
        },
      };

    case 'TOGGLE_DETAIL_PANEL': {
      const willOpen =
        action.payload !== undefined ? action.payload : !state.isDetailPanelOpen;
      return {
        ...state,
        isDetailPanelOpen: willOpen,
        isNetworkPanelOpen: willOpen ? false : state.isNetworkPanelOpen,
      };
    }

    case 'TOGGLE_NETWORK_PANEL': {
      const willOpen =
        action.payload !== undefined ? action.payload : !state.isNetworkPanelOpen;
      const claim = state.selectedClaimId
        ? state.claims.find((c) => c.metadata.claimId === state.selectedClaimId)
        : state.claims[0];
      return {
        ...state,
        isNetworkPanelOpen: willOpen,
        isDetailPanelOpen: willOpen ? false : state.isDetailPanelOpen,
        selectedClaimId: state.selectedClaimId ?? claim?.metadata.claimId ?? null,
        activeNetworkGraph:
          state.activeNetworkGraph ?? (claim ? buildNetworkGraphForClaim(claim) : null),
      };
    }

    case 'TOGGLE_PIN_CLAIM':
      return {
        ...state,
        claims: state.claims.map((c) =>
          c.metadata.claimId === action.payload
            ? { ...c, isPinned: !c.isPinned }
            : c
        ),
      };

    case 'SET_INVESTIGATOR_NOTES':
      return {
        ...state,
        claims: state.claims.map((c) =>
          c.metadata.claimId === action.payload.claimId
            ? { ...c, investigatorNotes: action.payload.notes }
            : c
        ),
      };

    default:
      return state;
  }
}

// ─── Filtering & Sorting Logic ──────────────────────────────────────────────

function applyFilters(
  claims: AgriGuardClaim[],
  filters: FilterState
): AgriGuardClaim[] {
  return claims.filter((claim) => {
    const { metadata, riskScore } = claim;

    // Free-text search
    if (filters.searchQuery) {
      const q = filters.searchQuery.toLowerCase();
      const searchable = [
        metadata.claimId,
        metadata.farmerName,
        metadata.assessorName,
        metadata.cropType,
        metadata.perilType,
        metadata.policyNumber,
        metadata.parcel.cluTractId,
        metadata.parcel.district,
        metadata.parcel.taluka,
      ]
        .join(' ')
        .toLowerCase();
      if (!searchable.includes(q)) return false;
    }

    // Risk tier filter
    if (filters.tiers.length > 0 && !filters.tiers.includes(riskScore.tier)) {
      return false;
    }

    // Crop type filter
    if (
      filters.cropTypes.length > 0 &&
      !filters.cropTypes.includes(metadata.cropType)
    ) {
      return false;
    }

    // Peril type filter
    if (
      filters.perilTypes.length > 0 &&
      !filters.perilTypes.includes(metadata.perilType)
    ) {
      return false;
    }

    // Composite score range
    if (
      riskScore.composite < filters.minCompositeScore ||
      riskScore.composite > filters.maxCompositeScore
    ) {
      return false;
    }

    // Pinned only
    if (filters.pinnedOnly && !claim.isPinned) {
      return false;
    }

    return true;
  });
}

function applySorting(
  claims: AgriGuardClaim[],
  sort: SortConfig
): AgriGuardClaim[] {
  const sorted = [...claims].sort((a, b) => {
    let comparison = 0;

    switch (sort.field) {
      case 'claimId':
        comparison = a.metadata.claimId.localeCompare(b.metadata.claimId);
        break;
      case 'composite':
        comparison = a.riskScore.composite - b.riskScore.composite;
        break;
      case 'claimAmountInr':
        comparison = a.metadata.claimAmountInr - b.metadata.claimAmountInr;
        break;
      case 'lossReportDate':
        comparison =
          new Date(a.metadata.lossReportDate).getTime() -
          new Date(b.metadata.lossReportDate).getTime();
        break;
      case 'cropType':
        comparison = a.metadata.cropType.localeCompare(b.metadata.cropType);
        break;
      case 'tier': {
        const tierOrder: Record<RiskTier, number> = {
          safe: 0,
          review: 1,
          investigate: 2,
        };
        comparison = tierOrder[a.riskScore.tier] - tierOrder[b.riskScore.tier];
        break;
      }
    }

    return sort.direction === 'asc' ? comparison : -comparison;
  });

  return sorted;
}

// ─── Context Definition ─────────────────────────────────────────────────────

interface ClaimsContextValue {
  state: ClaimsContextState;
  filteredClaims: AgriGuardClaim[];
  selectedClaim: AgriGuardClaim | null;
  stats: {
    totalClaims: number;
    totalExposureUsd: number;
    tierCounts: Record<RiskTier, number>;
    avgCompositeScore: number;
  };
  selectClaim: (claimId: string | null) => void;
  updateFilters: (partial: Partial<FilterState>) => void;
  resetFilters: () => void;
  setSort: (field: SortField, direction?: SortDirection) => void;
  toggleSortDirection: () => void;
  toggleDetailPanel: (open?: boolean) => void;
  toggleNetworkPanel: (open?: boolean) => void;
  togglePinClaim: (claimId: string) => void;
  setInvestigatorNotes: (claimId: string, notes: string) => void;
  refetchClaims: () => Promise<void>;
}

const ClaimsContext = createContext<ClaimsContextValue | undefined>(undefined);

// ─── Provider ───────────────────────────────────────────────────────────────

interface ClaimsProviderProps {
  children: ReactNode;
  initialClaims?: AgriGuardClaim[];
}

export function ClaimsProvider({ children, initialClaims }: ClaimsProviderProps) {
  const [state, dispatch] = useReducer(claimsReducer, {
    ...INITIAL_STATE,
    claims: initialClaims ?? [],
    isLoading: initialClaims ? false : true,
  });

  const stateRef = useRef(state);
  stateRef.current = state;
  const detailCache = useRef<Map<string, ApiClaimDetail>>(new Map());
  const detailApplied = useRef<Set<string>>(new Set());
  const networkCache = useRef<Map<string, NetworkGraph>>(new Map());

  // ── Network Fetch Helpers ──

  const fetchClaimDetail = useCallback(async (claimId: string) => {
    if (detailApplied.current.has(claimId)) return;
    try {
      let detail = detailCache.current.get(claimId);
      if (!detail) {
        const res = await fetch(`${API_BASE_URL}/claims/${claimId}`);
        if (!res.ok) return;
        detail = await res.json();
        detailCache.current.set(claimId, detail!);
      }
      const existing = stateRef.current.claims.find((claim) => claim.metadata.claimId === claimId);
      if (existing) {
        dispatch({ type: 'UPDATE_CLAIM', payload: updateClaimWithDetail(existing, detail!) });
        detailApplied.current.add(claimId);
      }
    } catch {
      // The list endpoint remains usable when optional detail requests fail.
    }
  }, []);

  const fetchClaimNetwork = useCallback(async (claimId: string) => {
    if (networkCache.current.has(claimId)) {
      dispatch({ type: 'SET_NETWORK_GRAPH', payload: networkCache.current.get(claimId)! });
      return;
    }

    try {
      const res = await fetch(`${API_BASE_URL}/claims/${claimId}/network`);
      if (!res.ok) return;
      const apiGraph: ApiNetworkGraph = await res.json();
      const mappedGraph = mapApiGraphToNetworkGraph(apiGraph);
      networkCache.current.set(claimId, mappedGraph);
      dispatch({ type: 'SET_NETWORK_GRAPH', payload: mappedGraph });
    } catch {
      // Keep existing or fallback graph if network endpoint is unreachable
    }
  }, []);

  // ── Fetch Claims List on Startup ──

  const loadClaims = useCallback(async () => {
    dispatch({ type: 'SET_LOADING', payload: true });
    dispatch({ type: 'SET_ERROR', payload: null });
    detailCache.current.clear();
    detailApplied.current.clear();
    networkCache.current.clear();

    try {
      const res = await fetch(`${API_BASE_URL}/claims`);
      if (!res.ok) {
        throw new Error(`Failed to load claims from backend (${res.status} ${res.statusText})`);
      }
      const data: ApiClaimSummary[] = await res.json();
      const saved = JSON.parse(localStorage.getItem('agriguard-demo-claim-state') || '{}') as Record<string, { isPinned?: boolean; investigatorNotes?: string }>;
      const claims = data.map((item) => {
        const claim = mapApiSummaryToClaim(item);
        const personal = saved[claim.metadata.claimId];
        return personal ? { ...claim, isPinned: !!personal.isPinned, investigatorNotes: personal.investigatorNotes || '' } : claim;
      });
      dispatch({ type: 'SET_CLAIMS', payload: claims });

    } catch (err: any) {
      dispatch({
        type: 'SET_ERROR',
        payload: err?.message || 'Unable to connect to AgriGuard backend at http://localhost:8000',
      });
    }
  }, []);

  useEffect(() => {
    if (!initialClaims) loadClaims();
  }, [initialClaims, loadClaims]);

  useEffect(() => {
    if (!state.claims.length) return;
    const saved = Object.fromEntries(state.claims.filter((claim) => claim.isPinned || claim.investigatorNotes).map((claim) => [claim.metadata.claimId, { isPinned: claim.isPinned, investigatorNotes: claim.investigatorNotes }]));
    localStorage.setItem('agriguard-demo-claim-state', JSON.stringify(saved));
  }, [state.claims]);

  // ── Fetch Detail and Graph whenever selectedClaimId changes ──

  useEffect(() => {
    if (state.selectedClaimId) {
      fetchClaimDetail(state.selectedClaimId);
      fetchClaimNetwork(state.selectedClaimId);
    }
  }, [state.selectedClaimId, state.claims, fetchClaimDetail, fetchClaimNetwork]);

  // ── Derived Data (Memoized) ──

  const filteredClaims = useMemo(
    () => applySorting(applyFilters(state.claims, state.filters), state.sort),
    [state.claims, state.filters, state.sort]
  );

  const selectedClaim = useMemo(
    () =>
      state.selectedClaimId
        ? state.claims.find((c) => c.metadata.claimId === state.selectedClaimId) ?? null
        : null,
    [state.claims, state.selectedClaimId]
  );

  const stats = useMemo(() => {
    const totalClaims = state.claims.length;
    const totalExposureUsd = state.claims.reduce(
      (sum, c) => sum + c.metadata.claimAmountInr,
      0
    );
    const tierCounts: Record<RiskTier, number> = { safe: 0, review: 0, investigate: 0 };
    let compositeSum = 0;
    for (const claim of state.claims) {
      tierCounts[claim.riskScore.tier]++;
      compositeSum += claim.riskScore.composite;
    }
    return {
      totalClaims,
      totalExposureUsd,
      tierCounts,
      avgCompositeScore: totalClaims > 0 ? compositeSum / totalClaims : 0,
    };
  }, [state.claims]);

  // ── Action Handlers ──

  const selectClaim = useCallback(
    (claimId: string | null) => dispatch({ type: 'SELECT_CLAIM', payload: claimId }),
    []
  );

  const updateFilters = useCallback(
    (partial: Partial<FilterState>) =>
      dispatch({ type: 'UPDATE_FILTERS', payload: partial }),
    []
  );

  const resetFilters = useCallback(
    () => dispatch({ type: 'RESET_FILTERS' }),
    []
  );

  const setSort = useCallback(
    (field: SortField, direction?: SortDirection) =>
      dispatch({
        type: 'SET_SORT',
        payload: { field, direction: direction ?? 'desc' },
      }),
    []
  );

  const toggleSortDirection = useCallback(
    () => dispatch({ type: 'TOGGLE_SORT_DIRECTION' }),
    []
  );

  const toggleDetailPanel = useCallback(
    (open?: boolean) => dispatch({ type: 'TOGGLE_DETAIL_PANEL', payload: open }),
    []
  );

  const toggleNetworkPanel = useCallback(
    (open?: boolean) =>
      dispatch({ type: 'TOGGLE_NETWORK_PANEL', payload: open }),
    []
  );

  const togglePinClaim = useCallback(
    (claimId: string) =>
      dispatch({ type: 'TOGGLE_PIN_CLAIM', payload: claimId }),
    []
  );

  const setInvestigatorNotes = useCallback(
    (claimId: string, notes: string) =>
      dispatch({
        type: 'SET_INVESTIGATOR_NOTES',
        payload: { claimId, notes },
      }),
    []
  );

  const contextValue = useMemo<ClaimsContextValue>(
    () => ({
      state,
      filteredClaims,
      selectedClaim,
      stats,
      selectClaim,
      updateFilters,
      resetFilters,
      setSort,
      toggleSortDirection,
      toggleDetailPanel,
      toggleNetworkPanel,
      togglePinClaim,
      setInvestigatorNotes,
      refetchClaims: loadClaims,
    }),
    [
      state,
      filteredClaims,
      selectedClaim,
      stats,
      selectClaim,
      updateFilters,
      resetFilters,
      setSort,
      toggleSortDirection,
      toggleDetailPanel,
      toggleNetworkPanel,
      togglePinClaim,
      setInvestigatorNotes,
      loadClaims,
    ]
  );

  return (
    <ClaimsContext.Provider value={contextValue}>
      {children}
    </ClaimsContext.Provider>
  );
}

// ─── Custom Hook ────────────────────────────────────────────────────────────

export function useClaims(): ClaimsContextValue {
  const context = useContext(ClaimsContext);
  if (context === undefined) {
    throw new Error(
      'useClaims() must be used within a <ClaimsProvider>. ' +
        'Wrap your component tree with <ClaimsProvider> in App.tsx.'
    );
  }
  return context;
}

export { ClaimsContext };
