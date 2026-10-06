"""Small Python service."""


class UserStore:
    """Keeps users in memory."""

    def create_user(self, email):
        """Create a user record."""
        return {"email": email}

    def save_state(self, email, state):
        """Save agent state for a user."""
        self.states = {email: state}
        return self.states


def load_config(path):
    """Load settings from a path."""
    return {"path": path, "retries": 3}
