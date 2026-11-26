/// <reference types="vitest/config" />
import { defineConfig } from 'vite';

export default defineConfig({
  server: { port: 5173, open: false },
  test: {
    // потоки вместо процессов: в песочнице kill() дочерних процессов запрещён
    pool: 'threads',
  },
});
