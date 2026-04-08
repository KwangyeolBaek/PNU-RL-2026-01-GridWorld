# -*- coding: utf-8 -*-
"""
GridWorld 환경
==============
텍스트 맵 문자열로 N×M GridWorld MDP를 구성합니다.

맵 기호: S=출발, G=목표, T=함정, W=벽, '.'/공백=빈칸
(G에 도착하면 지정된 보상을 받고 에피소드 종료.)

상태 표현: 정수 ID  s = row * ncols + col
  └─ to_pos(s)       → (row, col)
  └─ to_state(r, c)  → s

행동: 0=LEFT ←  1=UP ↑  2=DOWN ↓  3=RIGHT →
"""

import numpy as np

# ────────────────────────────────────────────
# 기본 제공 맵  (6×6)
# ────────────────────────────────────────────
MAP_DEFAULT = """
S.....
T.WWW.
..W...
.TW...
..WWW.
TG....
"""

MAP_SIMPLE = """
S.....
T.W...
T.W...
T.W...
T.W...
G.....
"""

MAP_CLIFF = """
S.....
T.....
T.....
T.....
T.....
G.....
"""



# ────────────────────────────────────────────
# GridWorld 클래스
# ────────────────────────────────────────────
class GridWorld:
    """텍스트 맵 기반 GridWorld 환경.
    사용 예) maze = GridWorld(map_str=MAP_DEFAULT, slip=0.0, gamma=0.99, step_reward=-1, goal_reward=100, trap_reward=-100, trap_terminal=True)

    Attributes
    ----------
    nrows, ncols : 격자 크기
    n_states     : 전체 상태 수 (nrows × ncols)
    n_actions    : 행동 수 (4)
    state        : 현재 상태 (정수 ID)
    """

    # 행동 인덱스 → (Δrow, Δcol)
    _DELTAS       = [(0, -1), (-1, 0), (1, 0), (0, 1)]
    ACTION_NAMES  = ['LEFT', 'UP', 'DOWN', 'RIGHT']
    ACTION_SYMS   = ['←', '↑', '↓', '→']
    n_actions     = 4

    
    def __init__(
        self,
        map_str:     str   = MAP_DEFAULT,  # 맵 문자열. 예) MAP_SIMPLE, MAP_6x6_CLIFF, 또는 직접 작성한 문자열
        slip:        float = 0.0,          # 미끄러짐 확률 (stochastic 환경). 예) 0.1 → 10% 확률로 무작위 이동
        gamma:       float = 0.99,         # 할인율 (discount factor). 예) 0.9, 0.95, 1.0(무할인)
        step_reward: float = -1,           # 한 스텝 이동 보상. 예) -0.1(약한 패널티), -5(강한 패널티)
        goal_reward: float = 100,           # 목표 도달 보상. 예) 10, 50, 200
        trap_reward: float = -100,          # 함정 도달 보상. 예) -10, -50, -200
        trap_terminal: bool = True,         # 함정 도달 시 종료 여부. True: 종료, False: 계속 진행
    ):
        self.slip        = slip
        self.gamma       = gamma
        self.step_reward = step_reward
        self.goal_reward = goal_reward
        self.trap_reward = trap_reward
        self.trap_terminal = trap_terminal
        self._parse(map_str)
        self.state = self.start

    # ── 맵 파싱 ──────────────────────────────
    def _parse(self, map_str: str):
        lines = [l for l in map_str.splitlines() if l.strip()]
        if not lines:
            raise ValueError("빈 맵입니다.")

        self.nrows = len(lines)
        self.ncols = max(len(l) for l in lines)
        lines = [l.ljust(self.ncols) for l in lines]   # 행 길이 통일

        self.walls = set()
        self.traps = set()
        self.start = -1   # -1: undefined 
        self.goal  = -1   # -1: undefined 
        self._grid = []   # 원본 기호 저장 (시각화용)

        for r, line in enumerate(lines):                # r = 행(row) 인덱스, line = 내용
            row = []
            for c, ch in enumerate(line):               # c = 열(column) 인덱스, ch = 내용(1칸)
                s  = self.to_state(r, c)                # (r,c) = state 번호 s로 변환
                ch = ch.upper() if ch.strip() else '.'  # 대문자로 변환. 빈 경우 '.'로
                row.append(ch)
                if   ch == 'W': self.walls.add(s)       # Wall
                elif ch == 'T': self.traps.add(s)       # Trap
                elif ch == 'S': self.start = s          # Start 
                elif ch == 'G': self.goal  = s          # Goal
            self._grid.append(row)

        self.n_states = self.nrows * self.ncols         # 총 state 갯수
        assert self.start >= 0, "맵에 출발점 'S'가 없습니다."
        assert self.goal  >= 0, "맵에 목표 'G'가 없습니다."

    # ── 좌표 변환 ────────────────────────────
    def to_state(self, row: int, col: int) -> int:  # 입력:(row, col) -> 출력:(state 번호 s)
        """(row, col) → 정수 상태 ID"""
        return row * self.ncols + col

    def to_pos(self, s: int) -> tuple[int, int]:    # 입력:(state 번호 s) -> (row, col)
        """정수 상태 ID → (row, col)"""
        return divmod(s, self.ncols)

    # ── 핵심 API ─────────────────────────────
    def reset(self) -> int:                         
        """에피소드 초기화 → 시작 상태(정수 ID) 반환"""
        self.state = self.start
        return self.state

    def step(self, action: int) -> tuple[int, float, bool]: # 1-step 액션 처리
        """                                                 # 입력: (self, action(0~3 숫자))
        한 스텝 실행.

        Returns: (next_state, reward, done)                 # 출력: (next_state, reward, done=종료 여부)
          next_state : 정수 ID
          reward     : float
          done       : bool
        """
        # stochastic 전이: slip 확률로 무작위 행동 (slip > 0 인 경우만)
        if self.slip > 0 and np.random.rand() < self.slip:  #
            action = np.random.randint(self.n_actions)

        # 이동 처리
        r, c   = self.to_pos(self.state)
        dr, dc = self._DELTAS[action]
        nr, nc = r + dr, c + dc
        cand   = self.to_state(nr, nc)  # 다음 상태 후보 (candidate)

        # 경계·벽 충돌 → 제자리
        if 0 <= nr < self.nrows and 0 <= nc < self.ncols and cand not in self.walls:
            nxt = cand
        else:
            nxt = self.state

        # 보상 및 종료
        if nxt == self.goal:                        
            reward, done = self.goal_reward, self.is_terminal(nxt)  # self.is_terminal(): 종료 상태이면 True 반환
        elif nxt in self.traps:                     
            reward, done = self.trap_reward, self.is_terminal(nxt)
        else:
            reward, done = self.step_reward, self.is_terminal(nxt)

        self.state = nxt
        return nxt, reward, done

    def is_terminal(self, s: int) -> bool:  ## 종료 상태 여부 ##
        if s == self.goal:              # G(목표) 상태인 경우, 종료
            return True
        if (s in self.traps):           # T(함정) 상태인 경우, trap_terminal 지정값에 따라 종료 여부 반환 (Default: True)
            return self.trap_terminal
        else:
            return False

    # ── 유틸리티 ─────────────────────────────
    def valid_states(self) -> list[int]:
        """벽이 아닌 상태 ID 목록"""
        return [s for s in range(self.n_states) if s not in self.walls]


    # ── 텍스트 출력 ──────────────────────────
    def __str__(self) -> str:
        """현재 에이전트 위치를 포함한 격자 출력 (테두리 없음)"""
        rows = []
        for r in range(self.nrows):
            line = ''
            for c in range(self.ncols):
                s  = self.to_state(r, c)
                ch = self._grid[r][c]
                if   s == self.state:          sym = 'A'
                elif ch in ('W','G','T','S'):  sym = ch
                else:                          sym = '.'
                line += sym + ' '
            rows.append(line.rstrip())

        info = (f"Map {self.nrows}×{self.ncols} | "
                f"Start {self.to_pos(self.start)} | "
                f"Goal {self.to_pos(self.goal)} | "
                f"Traps {sorted(self.to_pos(t) for t in self.traps)} | "
                f"Walls {len(self.walls)}")
        return info + '\n' + '\n'.join(rows)


# ────────────────────────────────────────────
# 간단한 동작 테스트
# ────────────────────────────────────────────
if __name__ == '__main__':
    env = GridWorld(MAP_DEFAULT, slip=0.0)
    print(env)

    # random policy로 에피소드 1회 실행
    s, total, steps, done = env.reset(), 0.0, 0, False
    while not done and steps < 200:
        s, r, done = env.step(np.random.randint(4))
        total += r
        steps += 1
    print(f"\nRandom rollout → steps: {steps}, reward: {total:.3f}, done: {done}")
