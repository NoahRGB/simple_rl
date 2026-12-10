# NoahRGB 11/2026
#
# a simple grid world / maze gymnasium environment
#
#


import numpy as np
import gymnasium as gym
from gymnasium import spaces
import matplotlib.pyplot as plt


FOUR_ROOMS = """
#########
#Saa#bbb#
#aaa#bbb#
#aaa.bbb#
##.###.##
#ccc#ddd#
#ccc.ddd#
#########
"""

FOUR_ROOMS_LARGE = """
#################
#Saaaaaa#bbbbbbb#
#aaaaaaa#bbbbbbb#
#aaaaaaa.bbbbbbb#
#aaaaaaa#bbbbbbb#
#aaaaaaa#bbbbbbb#
#aaaaaaa#bbbbbbb#
#aaaaaaa#bbbbbbb#
#####.#####.#####
#ccccccc#ddddddd#
#ccccccc#ddddddd#
#ccccccc#ddddddd#
#ccccccc.ddddddd#
#ccccccc#ddddddd#
#ccccccc#ddddddd#
#ccccccc#ddddddd#
#################
"""

# 41x41, 4x4 rooms of 9x9 connected like a maze
SIXTEEN_ROOMS = """
#########################################
#Snkieeaba#cnkoijplk#iioenkagn#iamlncbna#
#ibehggaabhakikejmgh#pmpgkpknl#lgocjlnig#
#eghloboif#kjefljifm#gfoedljab#gngmfdmob#
#akfjcnhom#ldmajgpdp#bjjoeokod#mpafkbikm#
#oghhpdhag#pjfpjpahnimghgidmbgmellloocbc#
#lpokpnabn#bpnpfcipf#ogndhfdom#copegikhc#
#olanlcjia#oleabmcio#oebhnjbkf#dgnpcimee#
#ddoddcbme#mjnimmaih#ehghnnklp#kfbidjanp#
#cngaopajn#mgnnbabfb#bekieplkp#mcangahgg#
###########################p###a#########
#gfhhplmae#peinkocik#fjplfbceocemekipjop#
#lknpdjcbk#alnckgooj#iljldmimi#ebipajhai#
#mlpijpfmd#fkjdkjojo#pbbihilfc#kgobllebf#
#gpndhjocm#ooecjbcbd#nkkphacek#ffblahlik#
#mdbajedlm#phipicepa#mkhnnhjmk#hoobinbgi#
#flpfmbhag#aopbnlemp#mlfjmldgf#lggijbogc#
#aglendcglnenapanage#pkpgiimio#dhdncloee#
#mjjobegob#hhagkgejppbeoekfnjo#kjhablkjb#
#nmienipef#mcfglmmhj#jmcfldepd#pncjfhjoo#
######d####e##########################n##
#bcldfjcpk#dfkfjpfde#iiakckodm#aikdmigac#
#lglpkljeb#jdbjjgkpm#obcfjllocgcfclgoefe#
#dnnejohoe#dbkacjhdi#ppbmhhgnd#jlgkblebe#
#fkingoafd#gpccgnanm#gahlnckin#lmnlgoinb#
#cilpbngpg#odfppbcao#fipnefnhc#pjmpjlnpi#
#jkphnembo#fkcfbipde#mdcdjiiak#fmnbejcgf#
#jllfjmlmiejhjehdilm#lcdfpakei#bnnhmhlef#
#chlmndkef#fjjjbongj#ckoooaald#dkamcjkdg#
#bpicnldfb#iiadhblml#nmghecelf#pjkimfjkn#
###n#########e#######################g###
#kjiagejfjkhfiedipjj#joggjipcg#dnibcohpb#
#eiaghdcop#iohpajaio#ndkcdgokh#dmjikcoeh#
#jcchajgdm#fjdfklkhe#pomenjemcijdbghiadb#
#mandffifj#glpcbedll#jpophigee#ldckieena#
#eikjjmkko#mcpcpbpbo#ijccmdahf#hhbdefgdm#
#ehopgggfj#kkmkebgjo#lfmkjnchb#lfmonhjob#
#hemphhlef#coiejaflp#kcklkcjgb#pknagcogk#
#gobcgjjng#pljdlcaldbkighcekgl#pcdlefooo#
#maekpealc#odcldiphe#dhmlbjdfm#nhdonjgmg#
#########################################
"""


def add_noisy_tv(layout, cells):
    # returns layout with each (row, col) in cells replaced by "!", a "noisy tv" cell
    # whose colour is re-randomised every timestep
    lines = [list(line) for line in layout.strip("\n").split("\n")]
    for row, col in cells:
        assert lines[row][col] not in "#S", f"noisy tv cell {(row, col)} must be on a floor cell"
        lines[row][col] = "!"
    return "\n" + "\n".join("".join(line) for line in lines) + "\n"


# SIXTEEN_ROOMS with a 3x3 noisy tv in the middle of the second room along the top
SIXTEEN_ROOMS_TV = add_noisy_tv(SIXTEEN_ROOMS, [(r, c) for r in range(4, 7) for c in range(14, 17)])

# layouts can be chosen by name in the env config, e.g. kwargs: {layout: sixteen_rooms}
LAYOUTS = {
    "four_rooms": FOUR_ROOMS,
    "four_rooms_large": FOUR_ROOMS_LARGE,
    "sixteen_rooms": SIXTEEN_ROOMS,
    "sixteen_rooms_tv": SIXTEEN_ROOMS_TV,
}

MOVES = np.array([[-1, 0], [0, 1], [1, 0], [0, -1]])

# colours
WALL = np.array([40, 40, 40], dtype=np.uint8)
FLOOR = np.array([220, 220, 220], dtype=np.uint8)
PLAYER = np.array([255, 255, 255], dtype=np.uint8)

ROOM_COLOURS = {k: np.array(v, dtype=np.uint8) for k, v in {
    "a": (255, 0, 0), # red
    "b": (0, 255, 0), # green
    "c": (0, 0, 255), # blue
    "d": (255, 255, 0), # yellow
    "e": (0, 255, 255), # cyan
    "f": (255, 0, 255), # magenta
    "g": (255, 128, 0), # orange
    "h": (128, 0, 255), # purple
    "i": (255, 128, 192), # pink
    "j": (128, 64, 0), # brown
    "k": (0, 128, 0), # dark green
    "l": (0, 0, 128), # navy
    "m": (0, 128, 128), # teal
    "n": (128, 128, 0), # olive
    "o": (128, 0, 0), # maroon
    "p": (128, 192, 255), # sky blue
}.items()}

# cell classes for the onehot patch in obs_mode="local": wall, floor (doors / start), then one per room
CELL_CLASSES = ["#", "."] + list(ROOM_COLOURS)
NUM_CELL_CLASSES = len(CELL_CLASSES)


class GridWorld(gym.Env):
    metadata = {"render_modes": ["rgb_array", "human", None], "render_fps": 10}


    def __init__(self, layout=SIXTEEN_ROOMS, img_size=64, max_steps=500, render_mode="rgb_array", obs_mode="rgb", reward_mode="none", view_size=5, window_size=512):
        super().__init__()
        assert render_mode in self.metadata["render_modes"], f"unknown render_mode {render_mode}"
        self.window_size = window_size # pixel size of the render_mode="human" window
        self.window = None
        self.clock = None
        assert obs_mode in ("rgb", "onehot", "local_rgb", "local"), f"unknown obs_mode {obs_mode}"
        assert view_size % 2 == 1, "view_size must be odd so the player is centred"
        self.view_size = view_size
        assert reward_mode in ("none", "count"), f"unknown reward_mode {reward_mode}"
        self.render_mode = render_mode
        self.obs_mode = obs_mode
        self.reward_mode = reward_mode
        self.img_size = img_size
        self.max_steps = max_steps

        layout = LAYOUTS.get(layout, layout) # a layout name or a raw layout string
        lines = layout.strip("\n").split("\n")
        grid = np.array([list(line) for line in lines])
        unknown = set(grid.flat) - set("#.S!") - set(ROOM_COLOURS)
        assert not unknown, f"unknown layout chars {sorted(unknown)}, use '#', '.', 'S', '!' or a-p"
        self.walls = grid == "#"
        self.height, self.width = self.walls.shape

        # "!" cells are a noisy tv: floor cells whose room colour is re-randomised every reset/step
        self.tv_cells = grid == "!"
        self.num_tv_cells = int(self.tv_cells.sum())

        # per-cell colour, (H, W, 3)
        self.cell_colours = np.empty((self.height, self.width, 3), dtype=np.uint8)
        self.cell_colours[:] = FLOOR
        self.cell_colours[self.walls] = WALL
        for ch, colour in ROOM_COLOURS.items():
            self.cell_colours[grid == ch] = colour

        # per-cell class index into CELL_CLASSES, (H, W). start counts as floor
        self.cell_classes = np.ones((self.height, self.width), dtype=np.int64) # floor
        for i, ch in enumerate(CELL_CLASSES):
            self.cell_classes[grid == ch] = i
        self.cell_px = self.img_size // max(self.height, self.width)
        assert self.cell_px >= 1, f"{self.height}x{self.width} layout is too big for img_size {self.img_size}"

        starts = np.argwhere(grid == "S")
        assert len(starts) == 1, "only one start pos (S) allowed"
        self.start = tuple(int(v) for v in starts[0])

        self.view_cell_px = self.img_size // view_size
        assert self.view_cell_px >= 1, f"view_size {view_size} is too big for img_size {self.img_size}"

        if obs_mode in ("rgb", "local_rgb"):
            self.observation_space = spaces.Box(
                low=0, high=255, shape=(img_size, img_size, 3), dtype=np.uint8)
        elif obs_mode == "local":
            # [row, col] normalised to [0, 1], then a flattened onehot cell class per cell of the view_size x view_size patch
            self.observation_space = spaces.Box(
                low=0.0, high=1.0, shape=(2 + view_size * view_size * NUM_CELL_CLASSES,), dtype=np.float32)
        else:
            # one entry per grid cell (row-major, index = row * width + col)
            self.observation_space = spaces.Box(
                low=0.0, high=1.0, shape=(self.height * self.width,), dtype=np.float32)
        self.action_space = spaces.Discrete(4)

        self.pos = None
        self.t = 0

        # lifelong visit counts (never reset between episodes), used by reward_mode="count"
        self.visit_counts = np.zeros((self.height, self.width))

    def _randomise_tv(self):
        # give every noisy tv cell an independent random room colour (and the matching cell class)
        if self.num_tv_cells == 0:
            return
        rooms = self.np_random.integers(0, len(ROOM_COLOURS), size=self.num_tv_cells)
        self.cell_colours[self.tv_cells] = np.stack(list(ROOM_COLOURS.values()))[rooms]
        self.cell_classes[self.tv_cells] = CELL_CLASSES.index("a") + rooms

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.pos = self.start
        self.t = 0
        self._randomise_tv()
        obs = self.obs_at(self.pos)
        if self.render_mode == "human":
            self.render()
        return obs, self._info()

    def step(self, action):

        new_row = self.pos[0] + MOVES[action][0]
        new_col = self.pos[1] + MOVES[action][1]
        if not self.walls[new_row, new_col]:
            self.pos = (int(new_row), int(new_col)) 
        self.visit_counts[self.pos] += 1

        self.t += 1

        self._randomise_tv()
        obs = self.obs_at(self.pos)

        if self.reward_mode == "count":
            reward = 1 / np.sqrt(self.visit_counts[self.pos]) 
        else:
            reward = 0.0

        terminated = False # never terminated
        truncated = self.t >= self.max_steps
        if self.render_mode == "human":
            self.render()
        return obs, reward, terminated, truncated, self._info()

    def render(self):
        # what the agent sees (onehot/local obs aren't images, so fall back to the full maze)
        frame = self._render_obs(self.pos) if self.obs_mode in ("onehot", "local") else self.obs_at(self.pos)
        if self.render_mode == "rgb_array":
            return frame

        import pygame
        if self.window is None:
            pygame.init()
            pygame.display.set_caption(f"gridworld ({self.obs_mode})")
            self.window = pygame.display.set_mode((self.window_size, self.window_size))
            self.clock = pygame.time.Clock()
        pygame.event.pump() # keep the window responsive
        surface = pygame.surfarray.make_surface(frame.swapaxes(0, 1)) # (H, W, 3) -> (W, H, 3)
        self.window.blit(pygame.transform.scale(surface, self.window.get_size()), (0, 0)) # nearest neighbour
        pygame.display.flip()
        self.clock.tick(self.metadata["render_fps"])

    def close(self):
        if self.window is not None:
            import pygame
            pygame.display.quit()
            pygame.quit()
            self.window = None

    def render_at(self, pos):
        return self._render_obs(pos)

    def obs_at(self, pos):
        # the observation the agent would see at pos (depends on obs_mode)
        if self.obs_mode == "rgb":
            return self._render_obs(pos)
        if self.obs_mode == "local_rgb":
            return self._local_obs(pos)
        if self.obs_mode == "local":
            return self._local_vec_obs(pos)
        return self._onehot_obs(pos)

    def _local_vec_obs(self, pos):
        # [row / (H-1), col / (W-1)] then the view_size x view_size cells centred on the player,
        # each a onehot over CELL_CLASSES, flattened row-major (cell by cell). cells outside the grid count as wall
        r = self.view_size // 2
        padded = np.pad(self.cell_classes, r, constant_values=CELL_CLASSES.index("#"))
        row, col = pos
        patch = padded[row : row + self.view_size, col : col + self.view_size]
        patch_onehot = np.eye(NUM_CELL_CLASSES, dtype=np.float32)[patch] # (V, V, C)
        norm_pos = np.array([row / (self.height - 1), col / (self.width - 1)], dtype=np.float32)
        return np.concatenate([norm_pos, patch_onehot.flatten()])

    def _local_obs(self, pos):
        # view_size x view_size cells centred on the player, cells outside the grid drawn as wall
        r = self.view_size // 2
        padded = np.empty((self.height + 2 * r, self.width + 2 * r, 3), dtype=np.uint8)
        padded[:] = WALL
        padded[r : r + self.height, r : r + self.width] = self.cell_colours
        row, col = pos

        small_img = padded[row : row + self.view_size, col : col + self.view_size].copy()
        small_img[r, r] = PLAYER
        img = small_img.repeat(self.view_cell_px, axis=0).repeat(self.view_cell_px, axis=1)

        # pad to (self.img_size, self.img_size), e.g. 7 cells * 9px = 63 -> 64
        obs = np.empty((self.img_size, self.img_size, 3), dtype=np.uint8)
        obs[:] = WALL
        obs[:img.shape[0], :img.shape[1]] = img
        return obs

    def _onehot_obs(self, pos):
        obs = np.zeros(self.height * self.width, dtype=np.float32)
        row, col = pos
        obs[row * self.width + col] = 1.0
        return obs

    def _render_obs(self, pos):

        # make small image of cell colours then repeat to self.cell_px size
        img = self.cell_colours.repeat(self.cell_px, axis=0).repeat(self.cell_px, axis=1) # (H*C, W*C, 3)

        # set the player position
        row, col = pos
        img[row * self.cell_px : (row + 1) * self.cell_px, col * self.cell_px : (col + 1) * self.cell_px] = PLAYER

        # pad to be size (self.img_size, self.img_size), e.g. 64x64
        obs = np.empty((self.img_size, self.img_size, 3), dtype=np.uint8)
        obs[:] = WALL
        img_height, img_width = img.shape[:2]
        obs[:img_height, :img_width] = img

        # plt.imshow(obs)
        # plt.show()

        return obs

    def _info(self):
        # keep the true pos in the info logs
        return {"pos": tuple(self.pos) if self.pos is not None else None, "t": self.t}


if __name__ == "__main__":
    env = GridWorld()
    env.reset(seed=0)
    env.step(0)
    assert env.pos == env.start
    env.step(3)
    assert env.pos == env.start
    env.step(1)
    assert env.pos == (1, 2)

    from gymnasium.utils.env_checker import check_env
    check_env(GridWorld())

    env = GridWorld(obs_mode="onehot")
    obs, _ = env.reset(seed=0)
    assert obs.shape == (env.height * env.width,) and obs.sum() == 1.0
    assert obs[env.start[0] * env.width + env.start[1]] == 1.0
    check_env(GridWorld(obs_mode="onehot"))

    env = GridWorld(obs_mode="local_rgb")
    obs, _ = env.reset(seed=0)
    c = env.view_cell_px
    m = env.view_size // 2 # centre cell
    assert obs.shape == (64, 64, 3)
    assert (obs[m * c, m * c] == PLAYER).all() # player in the centre cell
    assert (obs[(m - 1) * c, m * c] == WALL).all() # wall above start
    assert (obs[m * c, (m + 1) * c] == env.cell_colours[env.start[0], env.start[1] + 1]).all() # room floor right of start
    assert (obs[0, 0] == WALL).all() # outside the grid drawn as wall
    check_env(GridWorld(obs_mode="local_rgb"))

    env = GridWorld(obs_mode="local", view_size=5)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (2 + 25 * NUM_CELL_CLASSES,)
    assert np.isclose(obs[0], 1 / (env.height - 1)) and np.isclose(obs[1], 1 / (env.width - 1))
    patch = obs[2:].reshape(5, 5, NUM_CELL_CLASSES)
    assert (patch.sum(-1) == 1.0).all() # exactly one class per cell
    classes = patch.argmax(-1)
    assert CELL_CLASSES[classes[2, 2]] == "." # player on the start cell, which counts as floor
    assert CELL_CLASSES[classes[1, 2]] == "#" # wall above start
    assert classes[2, 3] == env.cell_classes[env.start[0], env.start[1] + 1] # room floor right of start
    assert CELL_CLASSES[classes[2, 3]] in ROOM_COLOURS
    assert CELL_CLASSES[classes[0, 0]] == "#" # outside the grid counts as wall
    env.step(1)
    classes = env.obs_at(env.pos)[2:].reshape(5, 5, NUM_CELL_CLASSES).argmax(-1)
    assert CELL_CLASSES[classes[2, 1]] == "." # start cell now left of the player
    check_env(GridWorld(obs_mode="local", view_size=5))

    env = GridWorld(reward_mode="count")
    env.reset(seed=0)
    _, r, *_ = env.step(0) # bump wall at start: first visit counted, no div by zero
    assert r == 1.0
    _, r, *_ = env.step(0)
    assert np.isclose(r, 1 / np.sqrt(2))
    _, r, *_ = env.step(1) # new cell
    assert r == 1.0
    check_env(GridWorld(reward_mode="count"))

    # noisy tv: "!" right of the start, seen in the local patch while the agent stands still bumping a wall
    tv_layout = """
#####
#S!a#
#####
"""
    env = GridWorld(layout=tv_layout, obs_mode="local", view_size=3)
    assert not env.walls[1, 2] and env.num_tv_cells == 1 # the tv is walkable floor
    obs, _ = env.reset(seed=0)
    seen = set()
    for _ in range(200):
        obs, *_ = env.step(0) # bump the wall above, so only the tv can change the obs
        tv_class = obs[2:].reshape(3, 3, NUM_CELL_CLASSES).argmax(-1)[1, 2]
        assert CELL_CLASSES[tv_class] in ROOM_COLOURS # always a room colour
        assert env.cell_classes[1, 2] == tv_class
        assert (env.cell_colours[1, 2] == ROOM_COLOURS[CELL_CLASSES[tv_class]]).all() # colour and class agree
        seen.add(int(tv_class))
    assert len(seen) == len(ROOM_COLOURS) # every room colour shows up
    assert env.cell_classes[1, 3] == CELL_CLASSES.index("a") # normal cells never change

    # same seed -> same tv sequence
    def tv_sequence(seed):
        e = GridWorld(layout=tv_layout, obs_mode="local", view_size=3)
        e.reset(seed=seed)
        return [int(e.step(0)[0][2:].reshape(3, 3, NUM_CELL_CLASSES).argmax(-1)[1, 2]) for _ in range(20)]
    assert tv_sequence(1) == tv_sequence(1) and tv_sequence(1) != tv_sequence(2)

    env = GridWorld(layout="sixteen_rooms_tv", obs_mode="local")
    assert env.num_tv_cells == 9 and env.tv_cells[4:7, 14:17].all()
    assert (env.walls == GridWorld(layout="sixteen_rooms").walls).all() # same maze, tv cells are floor
    check_env(GridWorld(layout="sixteen_rooms_tv", obs_mode="local"))
