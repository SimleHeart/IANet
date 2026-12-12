"""CVPR 2019 IA blocks integrated into the Simple-ReID ResNet-50 backbone."""
from models.ResNet import ResNet50
from models.ia_blocks import IABlock


class IANet(ResNet50):
    def __init__(self, res4_stride=1, pretrained=True):
        super().__init__(res4_stride=res4_stride, pretrained=pretrained)
        self.ia2 = IABlock(512, 32, 16, 10, 20)
        self.ia3 = IABlock(1024, 16, 8, 5, 10)

    def forward(self, images):
        features = images
        for index, layer in enumerate(self.base):
            features = layer(features)
            if index == 5:
                features = self.ia2(features)
            elif index == 6:
                features = self.ia3(features)
        return self.bn(features.mean(dim=(2, 3)))
