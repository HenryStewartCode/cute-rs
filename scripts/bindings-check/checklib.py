# SPDX-License-Identifier: MIT OR Apache-2.0
"""A tiny recorder for the checks: each is run, its outcome printed, and the exit code says
whether all passed. A failure is shown as it happened (the exception and its message), never
turned into a pass."""

import sys
import traceback

_results = []


def check(name):
    """Decorator: run the function now and record whether it raised."""

    def wrap(fn):
        try:
            detail = fn()
            _results.append((name, True, detail or ""))
            print(f"PASS  {name}" + (f"  [{detail}]" if detail else ""), flush=True)
        except BaseException as e:  # noqa: BLE001 - every failure is reported
            _results.append((name, False, f"{type(e).__name__}: {e}"))
            print(f"FAIL  {name}\n      {type(e).__name__}: {e}", flush=True)
            if not isinstance(e, AssertionError):
                traceback.print_exc(limit=3, file=sys.stdout)
        return fn

    return wrap


def raises(exc_type, fn, *args, contains=(), **kwargs):
    """Call ``fn``; it must raise ``exc_type`` (exactly that class or a subclass) with all of
    ``contains`` in the message. Returns the message."""
    try:
        fn(*args, **kwargs)
    except exc_type as e:
        msg = str(e)
        for s in contains:
            assert s in msg, f"{s!r} missing from {type(e).__name__}: {msg}"
        return msg
    except BaseException as e:  # noqa: BLE001
        raise AssertionError(f"expected {exc_type.__name__}, got {type(e).__name__}: {e}") from e
    raise AssertionError(f"expected {exc_type.__name__}, nothing raised")


def finish(title):
    failed = [r for r in _results if not r[1]]
    print(f"\n{title}: {len(_results) - len(failed)} passed, {len(failed)} failed")
    for name, _, detail in failed:
        print(f"  FAILED {name}: {detail}")
    sys.exit(1 if failed else 0)
