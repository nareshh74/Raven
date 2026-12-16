"""Turn-wide discovery stalls distinguish repeats from mutations and moving polls."""

from raven.agent.loop.no_progress import NoProgressAction, NoProgressGuard, no_progress_key


def _guard():
    return NoProgressGuard(nudge_at=4, refuse_at=6, max_nudges=2, max_refusals=3)


def test_cumulative_repeat_is_not_rescued_by_unique_discovery():
    guard = _guard()
    for i in range(6):
        assert guard.check("read_file", {"path": "rules.md"})[0] is NoProgressAction.RUN
        guard.record("read_file", {"path": "rules.md"}, "unchanged rules")
        guard.record("tool_search", {"query": f"new spelling {i}"}, f"new discovery {i}")
    assert guard.check("read_file", {"path": "rules.md"})[0] is NoProgressAction.REFUSE


def test_mutation_resets_frozen_reads_and_turn_wide_repeats():
    guard = _guard()
    for i in range(10):
        guard.record("read_file", {"path": "rules.md", "offset": i}, "unchanged rules")
    assert guard.check("read_file", {"path": "new.md"})[0] is NoProgressAction.END_TURN
    assert guard.check("task_board", {"action": "create", "title": "Start work"})[0] is NoProgressAction.RUN
    guard.record("write_file", {"path": "rules.md"}, "wrote rules.md")
    for _ in range(6):
        assert guard.check("read_file", {"path": "rules.md"})[0] is NoProgressAction.RUN
        guard.record("read_file", {"path": "rules.md"}, "unchanged rules")
    assert guard.check("read_file", {"path": "rules.md"})[0] is NoProgressAction.REFUSE


def test_moving_poll_and_identical_sleep_remain_live():
    guard = _guard()
    for i in range(60):
        assert guard.check("exec", {"command": "sleep 5"})[0] is NoProgressAction.RUN
        guard.record("exec", {"command": "sleep 5"}, "Exit code: 0")
        assert guard.check("read_file", {"path": "progress.log"})[0] is NoProgressAction.RUN
        guard.record("read_file", {"path": "progress.log"}, f"{i}% complete")


def test_unique_research_reads_are_not_capped():
    guard = _guard()
    for i in range(100):
        arguments = {"path": f"paper-{i}.md"}
        assert guard.check("read_file", arguments)[0] is NoProgressAction.RUN
        guard.record("read_file", arguments, f"Unique finding {i}")


def test_task_board_relative_ages_are_not_progress():
    key = no_progress_key("task_board", {}, "Task pending (just now)")
    for age in ("1s ago", "12m ago", "2h ago", "3d ago"):
        assert no_progress_key("task_board", {}, f"Task pending ({age})") == key
    assert no_progress_key("task_board", {}, "Task completed (12m ago)") != key


def test_alternating_known_answers_do_not_reset_turn_wide_budget():
    guard = _guard()
    for i in range(11):
        guard.record("read_skill", {"name": "orchestration"}, f"Known section {i % 2}")
    assert guard.check("tool_search", {"query": "one more spelling"})[0] is NoProgressAction.END_TURN


def test_repeated_identical_successful_write_still_trips_guard():
    guard = _guard()
    call = ("write_file", {"path": "out.txt", "content": "same"})
    steps = []
    for _ in range(15):
        action, _ = guard.check(*call)
        if action is not NoProgressAction.RUN:
            steps.append(action.name.lower())
            if action is NoProgressAction.END_TURN:
                break
            continue
        guard.record(*call, "Wrote 4 bytes to out.txt")
        steps.append("run+nudge" if guard.take_nudge() else "run")
    assert steps == ["run"] * 3 + ["run+nudge"] + ["run"] * 2 + ["refuse"] * 3 + ["end_turn"]


def test_repeated_mutation_invalidates_reads_without_resetting_write_count():
    guard = _guard()
    write_a = ("write_file", {"path": "a", "content": "same"})
    guard.record(*write_a, "written")
    guard.record("write_file", {"path": "b"}, "written")
    for _ in range(6):
        guard.record("read_file", {"path": "b"}, "old")
    assert guard.check("read_file", {"path": "b"})[0] is NoProgressAction.REFUSE
    guard.record(*write_a, "written")
    assert guard.check("read_file", {"path": "b"})[0] is NoProgressAction.RUN
    for _ in range(4):
        guard.record(*write_a, "written")
    assert guard.check(*write_a)[0] is NoProgressAction.REFUSE


def test_search_misses_do_not_rescue_drifting_reads():
    guard = _guard()
    for i in range(5):
        guard.record("read_file", {"path": "same", "offset": i}, "same")
        query = f"missing {i}"
        guard.record("tool_search", {"query": query}, f"No tools matched '{query}'. Try broader or different keywords.")
    assert guard.check("read_file", {"path": "next"})[0] is NoProgressAction.END_TURN


def test_wait_rechecks_only_known_read_only_calls():
    for call in [
        ("exec", {"command": "touch output"}),
        ("unknown", {}),
        ("tool_call", {"name": "write_file", "arguments": {"path": "a"}}),
    ]:
        guard = _guard()
        for _ in range(6):
            guard.record(*call, "done")
        guard.record("exec", {"command": "sleep 5"}, "Exit code: 0", duration_ms=5_000)
        assert guard.check(*call)[0] is NoProgressAction.REFUSE


def test_productive_multi_file_research_resets_discovery_repeat_budget():
    guard = _guard()
    for i in range(12):
        guard.record("read_file", {"path": "shared.md", "offset": i}, "shared header")
        guard.record("read_file", {"path": f"fresh-{i}.md"}, f"unique content {i}")
        assert guard.check("read_file", {"path": f"next-{i}.md"})[0] is NoProgressAction.RUN


def test_real_task_board_recall_clock_ticking_ages_do_not_bypass_guard():
    from raven.agent.task_board.board import Board, TaskGroup
    from raven.agent.task_board.recall import list_groups

    board = Board(
        groups=[
            TaskGroup(
                id="g1",
                title="Sync",
                summary="Waiting for worker",
                status="running",
                created_at=0,
                updated_at=0,
            )
        ],
        unassigned=[],
    )
    guard = _guard()
    for minute in range(1, 12):
        text = list_groups(board, now_ms=minute * 60_000)
        action, _ = guard.check("task_board", {"action": "recall"})
        if action is NoProgressAction.END_TURN:
            break
        if action is NoProgressAction.RUN:
            guard.record("task_board", {"action": "recall"}, text)
    assert guard.check("task_board", {"action": "recall"})[0] is NoProgressAction.END_TURN
