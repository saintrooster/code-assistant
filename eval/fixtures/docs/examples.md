# Examples

Create a user and save a step:

    store = UserStore()
    user = store.create_user("ada@example.com")
    store.save_state("ada@example.com", {"step": 1})

Open a session:

    const client = new ApiClient("https://example.test")
    const session = createSession(client)
