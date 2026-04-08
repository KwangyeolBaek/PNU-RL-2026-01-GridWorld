# -*- coding: utf-8 -*-
"""
유틸리티 함수
=============
행동 선택, 에피소드 생성, 시각화 함수를 제공합니다.

  ※ Q-table 형태: np.ndarray, shape = (n_states, n_actions)
     V 배열 형태: np.ndarray, shape = (n_states,)
"""

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import platform

# 한글 폰트 자동 설정
_sys = platform.system()
if   _sys == 'Windows': matplotlib.rc('font', family='Malgun Gothic')
elif _sys == 'Darwin':  matplotlib.rc('font', family='AppleGothic')
else:                   matplotlib.rc('font', family='NanumGothic')
matplotlib.rcParams['axes.unicode_minus'] = False


# ────────────────────────────────────────────
# 행동 선택
# ────────────────────────────────────────────

def epsilon_greedy(Q: np.ndarray, state: int, epsilon: float) -> int:
    """ε-greedy 행동 선택.

    Args:
        Q      : Q-table, shape (n_stastes, n_actions)
        state  : 현재 정수 상태 ID
        epsilon: 탐험 확률
    Returns:
        선택된 행동 (int)
    """
    if np.random.rand() < epsilon:
        return np.random.randint(Q.shape[1])               # 무작위 탐험
    ties = np.flatnonzero(Q[state] == Q[state].max())      # 동점 처리
    return np.random.choice(ties)                          # greedy 선택


# ────────────────────────────────────────────
# 에피소드 생성
# ────────────────────────────────────────────

def generate_episode(env, Q: np.ndarray, epsilon: float,
                     max_steps: int = 500) -> list:
    """ε-greedy 정책으로 에피소드 하나를 생성합니다.

    Returns:
        episode : [(state, action, reward), ...]  정수 ID 기준
    """
    s       = env.reset()
    episode = []
    for _ in range(max_steps):
        a = epsilon_greedy(Q, s, epsilon)
        ns, r, done = env.step(a)
        episode.append((s, a, r))
        if done:
            break
        s = ns
    return episode


# ────────────────────────────────────────────
# 내부 공통 함수: 격자 기반 배경 그리기
# ────────────────────────────────────────────

def _draw_base(env, ax, title: str = ""):
    """벽·함정·S·G 배경을 그립니다 (내부용)."""
    ax.set_xlim(-0.5, env.ncols - 0.5)
    ax.set_ylim(env.nrows - 0.5, -0.5)   # row 0이 위
    ax.set_aspect('equal')
    ax.set_title(title, fontsize=13, fontweight='bold', pad=8)
    ax.set_xticks(range(env.ncols))
    ax.set_yticks(range(env.nrows))
    ax.tick_params(length=0)

    # 격자선
    for i in range(env.nrows + 1):
        ax.axhline(i - 0.5, color='#bdc3c7', lw=0.6)
    for j in range(env.ncols + 1):
        ax.axvline(j - 0.5, color='#bdc3c7', lw=0.6)

    # 셀 색상 및 기호 표시
    CELL_STYLE = {
        'W': ('#2c3e50', '#',  'white',   16),   # 벽
        'T': ('#e74c3c', 'T',  '#c0392b', 14),   # 함정
        'S': ('#3498db', 'S',  '#2980b9', 14),   # 출발
        'G': ('#2ecc71', 'G',  '#27ae60', 14),   # 목표
    }
    for r in range(env.nrows):
        for c in range(env.ncols):
            s  = env.to_state(r, c)
            ch = env._grid[r][c]
            if ch in CELL_STYLE:
                fc, sym, tc, fs = CELL_STYLE[ch]
                alpha = 1.0 if ch == 'W' else 0.25
                ax.add_patch(mpatches.Rectangle(
                    (c - 0.5, r - 0.5), 1, 1,
                    facecolor=fc, alpha=alpha, edgecolor='none'))
                ax.text(c, r, sym, ha='center', va='center',
                        fontsize=fs, color=tc, fontweight='bold')


# ────────────────────────────────────────────
# 시각화 함수
# ────────────────────────────────────────────

def draw_values(env, V: np.ndarray, title: str = "상태 가치 함수 V(s)"):
    """V(s) heatmap 시각화.

    Args:
        env : GridWorld 환경
        V   : 상태 가치 배열, shape (n_states,)
    """
    grid = V.reshape(env.nrows, env.ncols).astype(float)
    for s in env.walls:
        r, c = env.to_pos(s)
        grid[r, c] = np.nan    # 벽은 heatmap에서 제외

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    cmap = matplotlib.colormaps['plasma'].copy()
    cmap.set_bad('#2c3e50')    # 벽 색
    im = ax.imshow(grid, cmap=cmap, interpolation='nearest')
    plt.colorbar(im, ax=ax, shrink=0.8)

    # 각 셀에 값 텍스트 표시
    for r in range(env.nrows):
        for c in range(env.ncols):
            s = env.to_state(r, c)
            if s in env.walls:
                ax.text(c, r, '#', ha='center', va='center',
                        fontsize=13, color='white', fontweight='bold')
            else:
                ax.text(c, r, f'{V[s]:.2f}', ha='center', va='center',
                        fontsize=9, color='#2c3e50')

    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.set_xticks(range(env.ncols))
    ax.set_yticks(range(env.nrows))
    plt.tight_layout()
    return fig


def draw_policy(env, Q: np.ndarray, title: str = "학습된 정책"):
    """Q-table에서 greedy 정책을 화살표로 시각화.

    Args:
        Q : Q-table, shape (n_states, n_actions)
    """
    
    ACTION_SYMS   = ['←', '↑', '↓', '→']
    
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    _draw_base(env, ax, title)

    for r in range(env.nrows):
        for c in range(env.ncols):
            s = env.to_state(r, c)
            if s in env.walls:
                ax.text(c, r, '#', ha='center', va='center',
                        fontsize=13, color='white', fontweight='bold')
            else:
                arrow = ACTION_SYMS[np.argmax(Q[s])]
                ax.text(c, r, arrow, ha='center', va='center',
                        fontsize=13, color='black')
    ax.set_xticks(range(env.ncols))
    ax.set_yticks(range(env.nrows))
    plt.tight_layout()
    return fig

    """  
    # 행동별 화살표 방향: LEFT UP DOWN RIGHT
    DX = [-0.35, 0,  0, 0.35]
    DY = [0, -0.35, 0.35, 0]

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    _draw_base(env, ax, title)

    for s in env.valid_states():
        if s == env.goal or np.all(Q[s] == 0):
            continue
        r, c  = env.to_pos(s)
        best  = np.argmax(Q[s])
        ax.annotate('',
            xy=(c + DX[best], r + DY[best]), xytext=(c, r),
            arrowprops=dict(arrowstyle='->', color='#2c3e50', lw=1.8))

    plt.tight_layout()
    return fig
    """


def draw_path(env, Q: np.ndarray, title: str = "에이전트 이동 경로",
              max_steps: int = 100):
    """greedy 정책으로 이동한 경로를 숫자와 선으로 표시.

    Args:
        Q : Q-table, shape (n_states, n_actions)
    """
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    _draw_base(env, ax, title)

    # greedy 경로 수집
    s, path, done = env.reset(), [env.reset()], False
    for _ in range(max_steps):
        if env.is_terminal(s):
            break
        s, _, done = env.step(int(np.argmax(Q[s])))
        path.append(s)
        if done:
            break

    # 경로 선
    if len(path) > 1:
        rs = [env.to_pos(s)[0] for s in path]
        cs = [env.to_pos(s)[1] for s in path]
        ax.plot(cs, rs, '-', color='#8e44ad', alpha=0.4, lw=2)

    # 스텝 번호 표시
    for step_i, s in enumerate(path):
        r, c = env.to_pos(s)
        ax.text(c, r, str(step_i), ha='center', va='center',
                fontsize=10, color='#8e44ad', fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.15',
                          facecolor='#f1c40f', alpha=0.55))

    plt.tight_layout()
    return fig


def draw_learning_curve(rewards: list, title: str = "학습 곡선",
                        window: int = 50):
    """에피소드별 총 보상 학습 곡선.

    Args:
        rewards : 에피소드별 총 보상 리스트
        window  : 이동 평균 윈도우
    """
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(rewards, alpha=0.2, color='#3498db', label='원시 보상')

    if len(rewards) >= window:
        kernel = np.ones(window) / window
        ma     = np.convolve(rewards, kernel, mode='valid')
        ax.plot(range(window - 1, len(rewards)), ma,
                color='#e74c3c', lw=2, label=f'이동 평균 ({window})')
        ax.legend(fontsize=10)

    ax.set_xlabel('에피소드', fontsize=11)
    ax.set_ylabel('총 보상', fontsize=11)
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


def draw_comparison(results: dict, title: str = "알고리즘 비교",
                    window: int = 50):
    """여러 알고리즘 학습 곡선 비교.

    Args:
        results : {'알고리즘 이름': [에피소드별 보상], ...} # 딕셔너리 타입으로 results에 저장해서 넣을 것. 
    """
    COLORS = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6']
    fig, ax = plt.subplots(figsize=(9, 4.5))

    for i, (name, rews) in enumerate(results.items()):
        c = COLORS[i % len(COLORS)]
        ax.plot(rews, alpha=0.12, color=c)
        if len(rews) >= window:
            kernel = np.ones(window) / window
            ma     = np.convolve(rews, kernel, mode='valid')
            ax.plot(range(window - 1, len(rews)), ma,
                    color=c, lw=2, label=name)

    ax.set_xlabel('에피소드', fontsize=11)
    ax.set_ylabel('총 보상', fontsize=11)
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


# ────────────────────────────────────────────
# 동작 테스트
# ────────────────────────────────────────────
if __name__ == '__main__':
    from environment import GridWorld, DEFAULT_MAP

    env = GridWorld(DEFAULT_MAP)
    Q   = np.random.uniform(-0.1, 0.1, (env.n_states, env.n_actions))
    V   = Q.max(axis=1)

    print("draw_values()  →", draw_values(env, V, "V(s) 테스트"))
    print("draw_policy()  →", draw_policy(env, Q, "정책 테스트"))
    print("draw_path()    →", draw_path(env, Q,   "경로 테스트"))

    dummy_rewards = list(np.cumsum(np.random.randn(300) * 0.1 - 0.01))
    print("draw_learning_curve() →", draw_learning_curve(dummy_rewards))
    print("모든 시각화 함수 정상 동작")
