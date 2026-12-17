{
  description = "Flint 40B Gufo source extension, pinned Gufo package with this source added";
  inputs.gufo.url = "github:gufo-org/gufo/4c07096a292d2ae55860fab8996bac94c3f8f513";
  outputs = { self, gufo }: {
    packages.x86_64-linux.default = gufo.packages.x86_64-linux.default.override {
      extensions = [ self.outPath ];
    };
  };
}
