import { describe, expect, it } from "vitest";
import {
  parseEditResponse,
  submittedPointRoots,
} from "#src/datasource/graphene/edit_response.js";

describe("parseEditResponse", () => {
  it("reads the new roots and the operation id of a split", () => {
    expect(
      parseEditResponse({
        operation_id: "812345",
        new_root_ids: ["720575941234567891", "720575941234567892"],
      }),
    ).toEqual({
      newRoots: [720575941234567891n, 720575941234567892n],
      operationId: "812345",
    });
  });

  it("keeps roots past 2^53 exact, because they arrive as strings", () => {
    const { newRoots } = parseEditResponse({
      new_root_ids: ["18446744073709551615"],
    });
    expect(newRoots[0]).toBe(18446744073709551615n);
  });

  it("gives the operation id as a string when the server sends a number", () => {
    expect(
      parseEditResponse({ operation_id: 812345, new_root_ids: ["1"] })
        .operationId,
    ).toBe("812345");
  });

  it("gives undefined when there is no operation id", () => {
    expect(parseEditResponse({ new_root_ids: ["1"] }).operationId).toBe(
      undefined,
    );
    expect(
      parseEditResponse({ operation_id: null, new_root_ids: ["1"] })
        .operationId,
    ).toBe(undefined);
  });

  it("names the roots of the submitted points, each once", () => {
    // The state still holds the points, retargeted to a newer root.
    expect(
      submittedPointRoots(
        [{ rootId: 9n }, { rootId: 9n }],
        [{ rootId: 5n }, { rootId: 5n }],
      ),
    ).toEqual([9n, 5n]);
    // The state was cleared while the server was answering: the copies
    // taken at submit are all there is. (Read after the reset, as the code
    // once did, the live sets are always empty and nothing was deselected.)
    expect(submittedPointRoots([], [{ rootId: 5n }, { rootId: 6n }])).toEqual([
      5n,
      6n,
    ]);
    expect(submittedPointRoots([], [])).toEqual([]);
  });

  it("returns every root when a split leaves more than two pieces", () => {
    expect(
      parseEditResponse({ operation_id: "9", new_root_ids: ["1", "2", "3"] })
        .newRoots,
    ).toEqual([1n, 2n, 3n]);
  });

  it("reads a reply with no roots as no split", () => {
    expect(parseEditResponse({ operation_id: "9", new_root_ids: [] })).toEqual({
      newRoots: [],
      operationId: "9",
    });
  });

  it("refuses a reply without the list of roots: that is not 'no split'", () => {
    expect(() => parseEditResponse({})).toThrow(/new_root_ids/);
    expect(() => parseEditResponse(null)).toThrow(/new_root_ids/);
    expect(() => parseEditResponse({ operation_id: "9" })).toThrow();
    expect(() => parseEditResponse({ new_root_ids: "1" })).toThrow();
  });

  it("refuses a root that is not a number", () => {
    expect(() => parseEditResponse({ new_root_ids: ["abc"] })).toThrow();
  });
});
