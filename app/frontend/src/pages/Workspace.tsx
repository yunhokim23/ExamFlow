import { createContext, useContext, useEffect, useState } from 'react';
import { Link, NavLink, Outlet } from 'react-router-dom';
import { BookOpen, LayoutDashboard, FolderOpen, Plus, ArrowUpRight, UserRound, LogOut, ShieldCheck } from 'lucide-react';
import { client } from '@/lib/api';

type AuthState = 'loading' | 'authenticated' | 'anonymous';
const AuthContext = createContext<AuthState>('loading');
export function useAuthState() { return useContext(AuthContext); }
export function AuthGate({ children }: { children: React.ReactNode }) {
  const state = useAuthState();
  if (state === 'loading') return <div className="empty-state">로그인 상태를 확인하고 있어요…</div>;
  if (state === 'anonymous') return <div className="panel empty-state"><ShieldCheck size={40} /><h2>나만의 학습 공간에 로그인하세요</h2><p>프로젝트와 자료는 내 계정에 안전하게 저장됩니다.</p><Link className="btn primary" to="/login">로그인 · 회원가입</Link></div>;
  return <>{children}</>;
}
export default function Workspace() {
  const [state, setState] = useState<AuthState>('loading');
  useEffect(() => { client.auth.me().then(r => setState(r.data ? 'authenticated' : 'anonymous')).catch(() => setState('anonymous')); }, []);
  return <AuthContext.Provider value={state}><div className="workspace"><aside className="sidebar"><Link className="brand" to="/"><span className="brand-icon"><BookOpen size={22} /></span>ExamFlow<span className="brand-dot">.</span></Link><div className="workspace-label">나의 학습 공간</div><nav><NavLink to="/" end><LayoutDashboard size={19} />홈</NavLink><NavLink to="/projects"><FolderOpen size={19} />내 학습 프로젝트</NavLink><NavLink to="/new"><Plus size={19} />새 프로젝트 만들기</NavLink></nav><div className="sidebar-bottom"><div className="plan-box"><span className="badge">FREE PLAN</span><strong>작은 시작, 확실한 준비</strong><p>매월 프로젝트 2개로<br />나만의 공부 흐름을 만들어보세요.</p><Link to="/#free">무료 이용 안내 <ArrowUpRight size={14}/></Link></div><div className="privacy"><ShieldCheck size={15}/> 내 자료는 나에게만</div></div></aside><div className="main-wrap"><header className="topbar"><span>더 가볍게 공부하고, 더 자신 있게.</span><div><span className="phase-tag">1단계 · 학습 작업실</span>{state === 'authenticated' ? <><span className="avatar" aria-label="로그인됨"><UserRound size={18}/></span><button className="icon-button" aria-label="로그아웃" onClick={() => client.auth.logout()}><LogOut size={18}/></button></> : <Link to="/login" className="login-link">로그인 / 회원가입 <ArrowUpRight size={15}/></Link>}</div></header><main><Outlet /></main><footer>ExamFlow <span>시험 준비의 흐름을 바꾸다.</span><span>© 2026 ExamFlow</span></footer></div></div></AuthContext.Provider>;
}
