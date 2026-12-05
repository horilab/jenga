// 화면의 ESLint 설정 (docs/decisions/0005-game-screen.md의 4). 펜던트의 설정을 본떴다 (코드는 나누지 않는다).
//
// 경계 (horibot 0046의 4):
// - 8. 화면은 백엔드의 REST와 WSS만 안다: Zenoh와 horibot 코드를 가져오지 않는다.
// - 6. 바탕 화면 조각(@horilab/web)은 젠가 화면(@jenga/web)을 모른다.
// 꾸러미는 제 package.json에 적은 것만 가져온다. 무엇을 적어도 되는지는 tests/test_structure.py가 본다.

import { join } from "node:path";

import js from "@eslint/js";
import { defineConfig } from "eslint/config";
import { createTypeScriptImportResolver } from "eslint-import-resolver-typescript";
import { createNodeResolver, importX } from "eslint-plugin-import-x";
import reactHooks from "eslint-plugin-react-hooks";
import reactRefresh from "eslint-plugin-react-refresh";
import globals from "globals";
import tseslint from "typescript-eslint";

/** 시험과 설정 파일만 개발용 꾸러미(워크스페이스 뿌리의 도구 포함)를 쓴다 */
const DEV_FILES = [
  "**/test/**",
  "**/*.test.*",
  "**/vitest.config.*",
  "**/vite.config.*",
  "**/scripts/**",
  "eslint.config.js",
  "vitest.config.ts",
];
const ROOT = import.meta.dirname;
const BUS = {
  group: ["zenoh", "zenoh/*", "@eclipse-zenoh/*", "@horibot/*", "horibot*"],
  message:
    "화면은 백엔드의 REST와 WSS만 안다: Zenoh와 horibot 코드를 쓰지 않는다 (0046의 4의 경계 8)",
};

/** 꾸러미의 파일은 제 package.json에 적은 것만 가져온다 (시험 도구는 뿌리의 것도) */
function ownDependencies(folder) {
  return {
    files: [`${folder}/**`],
    rules: {
      "import-x/no-extraneous-dependencies": [
        "error",
        { packageDir: [join(ROOT, folder), ROOT], devDependencies: DEV_FILES },
      ],
    },
  };
}

export default defineConfig(
  { ignores: ["**/node_modules/", "**/dist/", "base/web/src/api.ts"] },
  js.configs.recommended,
  tseslint.configs.recommended,
  importX.flatConfigs.recommended,
  importX.flatConfigs.typescript,
  {
    languageOptions: { globals: { ...globals.browser } },
    settings: {
      "import-x/resolver-next": [
        createTypeScriptImportResolver({
          alwaysTryTypes: true,
          project: ["base/web/tsconfig.json", "web/tsconfig.json"],
          noWarnOnMultipleProjects: true,
        }),
        createNodeResolver(),
      ],
    },
    rules: {
      "import-x/no-extraneous-dependencies": [
        "error",
        { packageDir: [ROOT], devDependencies: DEV_FILES },
      ],
      "no-restricted-imports": ["error", { patterns: [BUS] }],
    },
  },
  ownDependencies("base/web"),
  ownDependencies("web"),
  reactHooks.configs.flat.recommended,
  { files: ["web/src/**/*.tsx"], ...reactRefresh.configs.vite },
  {
    files: ["base/web/**"],
    rules: {
      "no-restricted-imports": [
        "error",
        {
          patterns: [
            BUS,
            {
              group: ["@jenga/*", "**/web/src/**"],
              message: "바탕 화면 조각은 젠가 화면을 모른다 (0046의 4의 경계 6)",
            },
          ],
        },
      ],
    },
  },
  {
    files: ["**/*.mjs", "**/scripts/**", "**/*.config.*", "eslint.config.js"],
    languageOptions: { globals: { ...globals.node } },
  },
  {
    // 플러그인들이 기본 내보내기와 같은 이름의 이름 내보내기를 같이 둔다 (이 파일에서는 헷갈릴 일이 없다)
    files: ["eslint.config.js"],
    rules: {
      "import-x/no-named-as-default": "off",
      "import-x/no-named-as-default-member": "off",
    },
  },
);
