import cProfile
import pstats
import io
from contextlib import redirect_stdout
from agent_training.Helpers.logging_helpers import create_log_file, write_log_to_csv, parse_observation

def profile_code():
    from agent_training import train_test

if __name__ == "__main__":
    pr = cProfile.Profile()
    pr.enable()
    profile_code()
    pr.disable()

    s = io.StringIO()
    sortby = 'cumulative'
    with redirect_stdout(s):
        ps = pstats.Stats(pr, stream=s).sort_stats(sortby)
        ps.print_stats()
    with open("profiling_results.txt", "w") as f:
        f.write(s.getvalue())
