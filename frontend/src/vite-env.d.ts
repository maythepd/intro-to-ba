/// <reference types="vite/client" />

declare module "vite/client" {
}

interface ImportMetaEnv {
  readonly VITE_API_BASE_URL?: string;
  [key: string]: any;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}
