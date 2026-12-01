"""Stand-ins for the standard output of grade_pr and the ownership guard, and the terminal control
characters a pull request can put into the lines they print."""

import io

ESC, CR, RLO = "\N{ESCAPE}", "\N{CARRIAGE RETURN}", "\N{RIGHT-TO-LEFT OVERRIDE}"


class ClosedOutput:
    """A standard output whose reader has gone, as a pipe into a program that already exited. Buffered, it
    keeps what is written and fails only when flushed, as a pipe's buffer does; unbuffered, the write fails
    at once."""

    def __init__(self, error, buffered=False):
        self.error = error
        self.buffered = buffered

    def write(self, text):
        if not self.buffered:
            raise self.error
        return len(text)

    def flush(self):
        raise self.error


def cp1252_output() -> io.TextIOWrapper:
    """A standard output that encodes cp1252 and fails on any other character, as Python's standard output
    does into a pipe on Windows; read what it got with written()."""
    return io.TextIOWrapper(io.BytesIO(), encoding="cp1252")


def written(output: io.TextIOWrapper) -> str:
    """The text a cp1252_output() received, decoded as the cp1252 it wrote."""
    output.flush()
    return output.buffer.getvalue().decode("cp1252")
