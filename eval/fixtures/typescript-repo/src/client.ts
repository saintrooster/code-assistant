export class ApiClient {
  constructor(private baseUrl: string) {}

  connect(): string {
    return this.baseUrl;
  }
}

export function createSession(client: ApiClient): string {
  return client.connect();
}
