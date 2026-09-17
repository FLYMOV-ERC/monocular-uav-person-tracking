#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from geometry_msgs.msg import PointStamped


class ClickedPointSubscriber(Node):
    def __init__(self):
        super().__init__('clicked_point_subscriber')

        # QoS profile compatível com RViz
        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )

        # Criar subscription para o tópico /clicked_point
        self.subscription = self.create_subscription(
            PointStamped,
            '/clicked_point',
            self.point_callback,
            qos_profile)

        self.get_logger().info('Subscriber iniciado, aguardando pontos...')
        self.get_logger().info('Aguardando mensagens no tópico: /clicked_point')

    def point_callback(self, msg):
        """Callback chamado quando um novo ponto é publicado"""
        # Acessar as coordenadas do ponto
        x = msg.point.x
        y = msg.point.y
        z = msg.point.z

        # Frame de referência
        frame_id = msg.header.frame_id

        # Timestamp
        timestamp = msg.header.stamp

        # Exibir os valores
        self.get_logger().info(f'Ponto recebido:')
        self.get_logger().info(f'  x: {x}')
        self.get_logger().info(f'  y: {y}')
        self.get_logger().info(f'  z: {z}')
        self.get_logger().info(f'  frame: {frame_id}')

        # Aqui você pode processar o ponto como quiser
        # Por exemplo, salvar em uma lista, enviar para outro tópico, etc.


def main(args=None):
    rclpy.init(args=args)
    node = ClickedPointSubscriber()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass

    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
